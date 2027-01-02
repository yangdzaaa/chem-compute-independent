from __future__ import annotations

import json
import math
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime
from functools import partial
from importlib.util import find_spec
from pathlib import Path
from urllib.parse import urlparse

from chem_compute_core.durable_state import durable_state_payload_sha256
from chem_compute_core.engine_worker import worker_artifact_read_root, worker_local_input
from chem_compute_core.execution_mode import (
    ExecutionMode,
    active_execution_mode,
    configured_execution_mode,
)
from chem_compute_core.file_output import write_new_text
from chem_compute_ml.acquisition_continuation import AcquisitionBalance, next_round
from chem_compute_ml.active_learning import MlActiveLearningBridgeRequest
from chem_compute_ml.candidate_predictions import (
    MlCandidatePredictionRequest,
    import_ml_candidate_predictions,
)
from chem_compute_ml.feature_explanation import FeatureExplanation, explain_grouped_regression_run
from chem_compute_ml.grouped_csv import (
    CandidateCsv,
    ContrastCsv,
    CsvReference,
    GroupedCsv,
    candidate_view,
    expand_csv,
    metal_split_audit,
)
from chem_compute_ml.grouped_regression import (
    GroupedRegression,
    SissoppInspection,
    SissoppReport,
    TuningInterrupted,
    grouped_regression,
)
from chem_compute_ml.input_objects import (
    MlInputObjectPreviewRequest,
    prepare_ml_input_object_preview,
)
from chem_compute_ml.matrix_regression import MatrixRegression, StudyRegression, convert, digest
from chem_compute_ml.mlp_workflow import (
    MlpReadRequest,
    MlpWorkflowRequest,
    inspect_mlp_workflow,
    run_mlp_workflow,
)
from chem_compute_ml.multiobjective_regression import (
    MultiobjectiveFit,
    MultiobjectivePredict,
    MultiobjectiveTuningInterrupted,
    fit_multiobjective,
    predict_multiobjective,
)
from chem_compute_ml.portable_forest import PredictGrouped, predict
from chem_compute_ml.prediction_evaluation import (
    MlPredictionEvaluationRequest,
    build_ml_interval_calibration_evidence,
    evaluate_ml_prediction_artifact,
)
from chem_compute_ml.ranking_archive import MlRankingSnapshot, build_ml_ranking_snapshot
from chem_compute_ml.regression_acquisition import AcquisitionFeedback
from chem_compute_ml.sparse_multiobjective import (
    ContrastCompletionBudget,
    ContrastTable,
    SparseAdsorptionTable,
    SparseMultiobjective,
    adsorption_csv_delta,
    contrast_endpoint_review,
    expand_adsorption_csv,
    expand_contrast_csv,
    fit_sparse_multiobjective,
    review_sparse_panel,
)
from chem_compute_ml.training_preview import (
    MlTrainingEvaluationPreviewRequest,
    compile_ml_training_evaluation_preview,
)
from chem_mcp_shared import B_DRIVE_MAIN_PYTHON, JsonDict, ToolSpec, object_schema, run_process
from pydantic import ValidationError

from servers.authorization import AuthorizationTicketRootPolicyError, resolve_project_root
from servers.ml_adsorption_panel import AdsorptionPanel, adsorption_panel
from servers.ml_adsorption_table import (
    AdsorptionTable,
    ReviewedAdsorptionTable,
    adsorption_table,
    reviewed_table_request,
)
from servers.ml_collected_feedback import tools as collected_feedback_tools
from servers.ml_data import _check_dataset_paths, _dataset_schema
from servers.ml_feedback import tools as feedback_tools
from servers.ml_materialized_state_collection import tools as materialized_state_collection_tools
from servers.ml_queue_admission import tools as queue_admission_tools
from servers.ml_queued_candidate_check import tools as queued_candidate_check_tools
from servers.ml_reopen import (
    ContrastEndpoint,
    ElectronicTable,
    EmtRefit,
    GroupedParity,
    PreflightEndpoint,
    ProspectiveGuard,
    SavedElectronic,
    SavedJointRegression,
    SavedPrediction,
    SavedPricePool,
    SavedRegression,
    SavedSparseLayer,
    contrast_endpoints,
    parity_report,
    previous_sparse_panel,
    protect_prospective_round,
    read_table,
    reopen_electronic,
    reopen_explanation,
    reopen_joint,
    reopen_prices,
    reopen_regression,
    reopen_status_model,
    saved_table,
)
from servers.ml_round_evaluation import tools as round_evaluation_tools
from servers.ml_round_preparation import tools as round_preparation_tools
from servers.ml_selection_handoff import (
    RankingSelection,
    ScreenStaticResults,
    SelectionStructures,
    ranked_static_observations,
    ranked_structures,
    screen_static_results,
    selected_structures,
)
from servers.ml_selection_sheet import continued_selection, expand_responses, review_selection
from servers.ml_sparse_preview import SparsePreview, review_completion_sources, sparse_preview
from servers.ml_state_admission import tools as state_admission_tools
from servers.ml_state_artifact_archive import tools as state_artifact_archive_tools
from servers.ml_state_artifact_materialization import tools as state_artifact_materialization_tools
from servers.ml_state_artifact_read import tools as state_artifact_read_tools
from servers.ml_state_collection import tools as state_collection_tools
from servers.ml_state_inspection import tools as state_inspection_tools
from servers.ml_state_publication import tools as state_publication_tools
from servers.ml_state_reconciliation import tools as state_reconciliation_tools
from servers.ml_state_recovery import tools as state_recovery_tools
from servers.ml_state_submission import tools as state_submission_tools
from servers.ml_training_manifest import tools as training_manifest_tools
from servers.ml_training_publication import tools as training_publication_tools
from servers.ml_vasp_labels import VaspTrajectoryLabels, vasp_trajectory_labels
from servers.ml_vasp_preparation import tools as vasp_preparation_tools
from servers.parser_checkpoint_inspection import parser_checkpoint_inspection_tool

MAIN_PYTHON = str(B_DRIVE_MAIN_PYTHON)


def tools() -> list[ToolSpec]:
    return [
        *training_manifest_tools(),
        *training_publication_tools(),
        *feedback_tools(),
        *collected_feedback_tools(),
        *round_preparation_tools(),
        *round_evaluation_tools(),
        *queue_admission_tools(),
        *vasp_preparation_tools(),
        *state_admission_tools(),
        *state_collection_tools(),
        *state_inspection_tools(),
        *queued_candidate_check_tools(),
        *state_publication_tools(),
        *state_reconciliation_tools(),
        *state_artifact_read_tools(),
        *state_artifact_archive_tools(),
        *state_artifact_materialization_tools(),
        *materialized_state_collection_tools(),
        parser_checkpoint_inspection_tool(
            name="ml_train_inspect_vasp_parser_checkpoint",
            expected_schema_version="chem.compute.ml.vasp-parser-checkpoint.v1",
            description=(
                "Inspect a caller-retained ML seven-file VASP parser checkpoint entirely in memory. "
                "Accept only the checkpoint envelope; do not provide project, path, database, "
                "evidence, submission or source locator fields. This validates integrity only "
                "and does not authenticate source issuance, reread files, reparse, train or qualify science."
            ),
        ),
        *state_recovery_tools(),
        *state_submission_tools(),
        ToolSpec(
            name="ml_train_mlp",
            description=(
                "Execute a bounded local MLP workflow and publish one complete JSON receipt "
                "in an existing output_dir inside CHEM_COMPUTE_EVIDENCE_ROOT. Operations: "
                "import_aimd (time then geometry order), revise_dataset, fit (optional same-architecture initial model), validate, score, "
                "relax (fixed-cell ASE FIRE or stress-trained variable-cell ASE FrechetCellFilter), dynamics (optional previous segment), "
                "neb (fixed-cell ASE improved tangent), and plan_relabel using a label budget. "
                "Relaxation checks the initial active force and, for variable cells, stress before moving. "
                "Zero completed steps can be converged. "
                "NEB convergence covers projected interior forces. Compare endpoint_active_fmax_ev_per_angstrom "
                "against your relaxation criterion and inspect peak_interior separately. "
                "Use feedback_plan and previous_import to accumulate partial returned labels. "
                "Use distinct parent and trajectory groups across splits. Never train on held-out or "
                "failed labels. plan_relabel checks family restrictions before charging per-label costs. "
                "Use revise_dataset to append, correct or withdraw digest-pinned labels in immutable shards. "
                "For large ExtXYZ inputs, frames.ase_labels[].select_by_source_index=true reads only"
                " the binding source_frame_index values, strictly increasing and zero-based in the same pinned file. "
                "Preserve header origin_trajectory_ref in source and require all declared force units to match eV/Å. "
                "A textual source_trajectory_id header also binds that origin across segmented ASE files. "
                "Use per-cell eV. source.energy_kind=free_energy takes ASE free_energy if present; "
                "otherwise energy must already be the bound channel. "
                "Bind frame charge and multiplicity in source.electronic_state when declared. "
                "Across splits, reject periodic copies even after cyclic reordering of the lattice vectors. "
                "Revisions validate affected keys against immutable split and source indexes. "
                "Retry the same revision to restore missing shards or indexes created by that request. "
                "Fit and validate select explicit frame IDs and fit protects declared holdout groups. "
                "Pass validation receipts in independent_holdouts when fine-tuning to protect "
                "their groups and geometries in descendant models. "
                "Use previous_plans, known_labels, and known_datasets during selection to avoid "
                "duplicate geometry including cyclic cell-axis reindexings. Dataset validation and test identities also protect holdouts. "
                "Use protected_models to exclude held-out groups and geometries from relabel selection. "
                "Use comparison_models for force-disagreement ranking with trajectory coverage "
                "under a bounded scoring budget. Read label_audit and evaluation_metrics in the "
                "read-only receipt tool for frame provenance and stratified error and support. "
                "Use local to select disagreement windows and captured support boundaries. "
                "Merge AIMD event selections with aimd_events and max_event_candidates. "
                "Pin reuse_scoring to a prior plan to reuse raw forces and energy per model digest "
                "and ordered geometry. Set publish_scoring_pages for a separate verified detail index. "
                "Retry an interrupted fit in the same directory to recover its completed training stage. "
                "Set checkpoint_every_epochs to resume CPU CHGNet Adam and random state at completed epochs. "
                "Read training_recovery and optimizer_checkpoint for the verified resume boundary. "
                "Set training_checkpoint_sha256 to verify an independently retained training digest. "
                "Use previous_evaluation to compare the same labels with the preceding generation. "
                "Use regression_tolerance and generation_trajectories for trajectory diagnostics. "
                "For fitted score, dynamics, relax or neb, pin model.force_comparison to the validate "
                "receipt to enforce generation_comparison.force_handoff.model_sha256. "
                "Inspect applied_force_handoff for the decision, model, panel and receipt digests. "
                "Validation status alone does not select a model. "
                "Use force_calibration for independent grouped force, energy and stress residual bounds and coverage. "
                "Use scoring_sources to merge digest-bound predictions from several prior plans. "
                "Use retry_feedback with previous_plans to reselect missing or rejected label frames. "
                "Use restart_mode=fork for a new trajectory initialized at a prior accepted geometry. "
                "Variable-cell relax requires a fully periodic system, a stress-trained fitted artifact, no fixed atoms, and explicit stress_fmax_ev_per_angstrom3; it stops at the model's trained volume or minimum-distance boundary. "
                "Dynamics can record stress and capture a rejected support-boundary geometry. "
                "Score a saved step with trajectory_frame and the matching segment model and state. "
                "Keep each score record's ordered_geometry_sha256 and model_sha256 for aligned force comparisons. "
                "Compact failures report count and first_offset per code in frame_failures (under validation for fit). "
                "Score batches reuse exact ordered geometries with one CPU model load. "
                "Use file and model SHA-256 values returned by prior calls. Exact repeat calls "
                "reuse the verified receipt. Compact replies omit arrays and weights. "
                "Inputs stay in project_root or the explicit evidence artifact read scope. "
                "Use mlp_read_receipt for details and trajectory extxyz."
            ),
            input_schema=MlpWorkflowRequest.model_json_schema(),
            handler=ml_train_mlp,
            annotations={
                "readOnlyHint": False, "destructiveHint": False,
                "idempotentHint": True, "openWorldHint": False,
            },
        ),
        ToolSpec(
            name="mlp_read_receipt",
            description=(
                "Read a SHA-256-bound MLP workflow receipt. Inspect the summary, model, checkpoint, "
                "relabel manifest, paged frames or records, or a paged extxyz trajectory. "
                "For up to 64 pinned relax receipts use operation=review_relaxations with samples "
                "and explicit min_distance_angstrom, max_displacement_angstrom and max_principal_strain limits. "
                "Inspect per-sample reasons and eligible seed requests. Old snapshots lack initial coordinates. "
                "Optional samples[].first_force_receipt (path,sha256) reads saved vasp_diagnose_convergence "
                "results with first_force_reference for per-row mapped errors, no pooled DFT or accuracy claim. "
                "Use relaxation_seed to project a fitted or registered FIRE endpoint as POSCAR, "
                "including both atom permutations, fixed indices and separate electronic state. "
                "Set include_force_review=true to reuse force_review.ml and atom_map with "
                "mlip_compare_model_agreement and the matching VASP first_force_reference. "
                "Optional seed_preview supplies task_family, periodic_boundary_flags and kpoints "
                "for a read-only VASP input preview; no DFT result or submission. "
                "Use dataset_quality before fitting for element and class counts across active splits "
                "and training-only force peaks with a review export. Neither rejection nor validation. "
                "Use dataset_labels or dataset_export to page selected splits, and dataset_diff "
                "with a pinned compare_dataset for added, changed and withdrawn labels. "
                "For a named split, reuse dataset_labels.selection or a direct update's dataset_diff.page_selections "
                "(added/changed). Pass export_request to read ordered frame_ids as dataset_export or dataset_mace_extxyz. "
                "On either label export, pass ase_label_file={path,sha256} for one original ExtXYZ file "
                "to check the page by pinned source index. Inspect ase_review; mismatches withhold the checked "
                "MACE page, not archived observations. "
                "Export dataset_prediction_extxyz for label-free validation or test structures. "
                "Reuse geometry_request.frame_ids for a diagnostic subset with the same ordered IDs "
                "in dataset_prediction_extxyz and dataset_prediction_errors, never in a split summary. "
                "With explicit holdout frame_ids, dataset_prediction_extxyz also accepts static seed_preview "
                "for per-item structure_review, POSCAR atom mapping and a read-only VASP preview. "
                "Check reference_context for energy convention, method and electronic state. "
                "Use dataset_prediction_errors with the same split/offset/limit and pinned predictions "
                "(optional baseline) in ASE or MACE columns preserving label_digest and atom order. "
                "For pooled errors use dataset_prediction_summary with evaluation_receipt (a saved fit or validate "
                "file reference), one ExtXYZ file or a list of up to 64 pinned "
                "ExtXYZ files per role in any frame order (8 MB ExtXYZ per role). Each role must cover the validation or "
                "test split exactly once across its files, up to 512 frames. Both reports retain shared "
                "source links across label revisions when grouping evaluated rows. Neither report independently "
                "qualifies a model; no model is loaded. Inspect geometry_request and peak_atom for the "
                "largest force-vector error, distinct from frame RMSE. Set export_format=csv for one row per role and frame. "
                "Use scoring_forces for up to 16 model/frame force records per page and cold_read "
                "to decode the verified file again. Use scoring_index to read only selected page blocks. "
                "Set artifact_read_root explicitly for an evidence directory outside the project."
            ),
            input_schema=MlpReadRequest.model_json_schema(),
            handler=mlp_read_receipt,
            annotations=_preview_annotations(),
        ),
        ToolSpec(
            name="ml_train_import_candidate_predictions",
            description=(
                "导入外部预测结果: 按候选编号核对已有分数和不确定性。不运行模型。 "
                "Import transferred prediction/score/standard-deviation rows for an entire "
                "candidate CSV pool. Preserve source failures and parent holdouts. "
                "Keep exact, trimmed, printable candidate IDs in both sources. "
                "Bind exact input rows and the evaluated model without "
                "loading a model or verifying calibration. All source uri values must be "
                "absolute project-local file paths or local file URIs, except historical model/"
                "prediction artifacts admitted by explicit artifact_read_root. Pools remain project-local. "
                "For later electrochemical feedback, bind "
                "label_identity_spec in both request and prediction file with explicit reaction "
                "and complete structure columns. Return receipt and derived benchmark_payload. "
                "CSV or prediction-row eligibility restrictions mark raw receipt scores eligible=false "
                "and omit affected rows from benchmark_payload.candidate_scores."
                " Optional known_label_exclusion uses explicit frozen-to-pool column_pairs, "
                "exact_csv_key strategy, versioned method_profile_ref, max_match_references "
                "and source_refs to exclude known labels before ranking; full pool remains verified."
            ),
            input_schema=_artifact_scope_schema(
                _dataset_schema("request", MlCandidatePredictionRequest)
            ),
            handler=ml_train_import_candidate_predictions,
            annotations=_preview_annotations(),
        ),
        ToolSpec(
            name="ml_train_evaluate_predictions",
            description=(
                "CHON吸附能预测 sparse_multiobjective_v1 按金属分组查element_transfer、预算补算。静态吸附表 adsorption_table_v1。"
                "已有模型 predict_grouped_v1 receipt_path。grouped_parity_v1。 artifact={receipt_path,expected_file_sha256}。 "
                "分组留出图用 grouped_parity_v1。 "
                "稀疏多目标加 layer。预测需 expected_sha256、features、candidates。归档公式配具名带单位 CSV 可省 features。 "
                "预测两行或整表均可重开模型不重训。对已保存的随机森林仅在指定 local_sample_ids 时计算局部解释。"
                "已保存模型的候选预测与结构复核按样本核对 predictions 和 domain。最差样本请查留组误差。 "
                "For transferred predictions and frozen CSV, recompute explicit holdout MAE/RMSE. "
                "This evaluation mode verifies opaque model bytes and declared provenance without loading a model or "
                "training/inference. CSV source_path values must be absolute project paths; "
                "artifact uri values also accept local file URIs and an explicit artifact_read_root "
                "within the current evidence root. Dataset sources remain project-local. "
                "Return a replayable receipt; file consistency does not authenticate execution."
                " 区间复核: optional interval_spec selects v2 interval rows and recomputes full holdout "
                "coverage/widths under explicit nominal level, tolerance, method and unit. "
                "Returned calibration evidence binds these counts, without certifying uncertainty."
                " For grouped_regression_v1 with fixed-test mixed ASE EMT RF, supply only before and emt_feedback"
                " (pinned original training and accepted prediction results) to refit and rerank without new calculations."
                " See feedback_round, budget_guidance and remaining_pool.prediction_order."
                " For grouped_regression_v1, rows can be a project CSV reference (csv_path, "
                "expected_file_sha256, optional other_targets and descriptor_tables keyed by sample_id) instead of inline rows. Include sample_id, "
                "parent_id, material_id and named feature and target columns. Preserve source_sha256 "
                "and rotation_group if available. No missing values or mixed units. "
                " With rows.include_candidates=true only explicit split=candidate rows must have blank target;"
                " keep descriptors and unit columns complete. See candidates and table_audit.candidate_records."
                " Alternatively request.operation=grouped_regression_v1 fits a local in-memory "
                "random forest on inline values in features order. Supply source and unit per "
                "column, global material and parent IDs. Returns grouped CV and candidate predictions."
                " Set leave_out_by=element or material_class and omit folds for leave-one-category-out CV."
                " Supply that field, rotation_group and source_sha256 per row. Require at least two training"
                " categories with two independent groups each. Categories cannot cross explicit splits."
                " Optional label_evidence joins a declared DFT, electronic-structure, MLP or MKM label artifact and observation ID separately from the descriptor source. One method and unit per fit."
                " For independent intervals set coverage and specify split=train/calibration/test,"
                " rotation_group, element and species per row. verify_reload checks a local serialization roundtrip."
                " Inspect test_transfer against the train-only median by unseen element and selected input range."
                " Check test_neighbor_review for possible renamed relatives across train and test;"
                " proximity in selected features alone does not prove structural equivalence."
                " Insufficient calibration keeps independent test_predictions for feature_explanation_v1."
                " matrix_regression_v1 accepts DOS feature_matrix and labels joined by sample_id and source_sha256."
                " Local batch accepts only feature_explanation_v1, which explains an inline regression with an optional regression_receipt"
                " and explicit scope (training, out_of_fold or independent_test)."
                " In feature_explanation_v1 regression, reuse the original grouped CSV or pinned matrix"
                " references including additional_batches. Files are checked before analysis cache lookup."
                " For a saved grouped_regression_v1 result set regression={receipt_path, expected_file_sha256}"
                " instead of both inline inputs. Uses archived rows, not current source files. A cache miss"
                " refits to check the reference; a hit reuses the analysis. Keep any required independent pins."
                " For matrix_regression_v1 and predict_grouped_v1, feature_matrix may be"
                " {receipt_path, expected_file_sha256} for one successful project-local electronic-post"
                " JSON result (up to 32 MiB). The same reference works in matrix_regression_v1 additional_batches "
                "(64 MiB total). Do not repeat dataset or adsorption_study."
                " For matrix_regression_v1 feedback.plan and previous plans use the original plan or"
                " {receipt_path, expected_file_sha256} of a successful predict_grouped_v1 project result."
                " Keep each expected_plan_sha256 separately. No predictions become labels."
                " With feedback.new_batches=0, optional request.status_model={receipt_path, expected_file_sha256}"
                " checks the same saved matrix forest and returns statuses and next_round without refitting."
                " A study with known labels is replay-only at prediction, not an acquisition pool."
                " For ordinary descriptor CSV and static XML without DOS, adsorption_table_v1 checks one "
                "explicit isolated reference, clean slab and adsorbed run per sample. Use frozen_slab "
                "or paired_relaxations with the two original relaxation XMLs and initial slab atom mapping. "
                "For half H2 set isolated_coefficient={numerator:1,denominator:2}; delta is eV per adsorbed cell. "
                "Default fixed_cell or per_material with in_plane_axes_1based; unstrained_clean by material "
                "is needed only for matched-strain regression in per_material mode. Review CSV and "
                "regression_request for grouped_regression_v1; no training or activity inference. "
                "Check substrate_audit.element_holdout for independent groups and missing support before "
                "attempting leave_out_by=element. A request is not evidence of new-metal accuracy."
                " For request preparation only, adsorption_table_v1 with frozen_slab, species, features, CSV "
                "and reviewed_samples keyed by sample ID (receipt_path, expected_file_sha256, atoms_1based, "
                "facet, site_label, coverage_ml) reuses explicit vasp_real_adsorption_qualify reference reviews, "
                "not archive hypotheses. Confirm the returned static_request before separate XML checks."
                " adsorption_panel_v1 joins pinned detailed metal-site studies keyed by CHON formula, "
                "with facets keyed by substrate_id. Choose disjoint descriptors and one or more objectives. "
                "For NOH (H on O) vs NHO (H on N), set hydrogen_contact_max_angstrom for a unique contact "
                "check using periodic distances; compare the isolated references separately. "
                "Use covered_cell_contrast={left,right} to compare same-stoichiometry objectives "
                "(optionally keyed formula:variant) by measured covered-cell totals, left minus right in eV/cell. "
                "With descriptors, replay covered_cell_contrast.regression_request unchanged for leave-one-metal-out "
                "evaluation vs fold training mean and 1NN. Optional degeneracy_ev marks unresolved signs only. "
                "Set descriptors=[] for the pair alone without fitting or completion. "
                "Do not subtract adsorption labels with different isolated references. "
                "Review missing and pass sparse_request unchanged for grouped evaluation and optional completion."
                " To return refreshed full studies, repeat adsorption_panel_v1 with unchanged budget and previous_panel "
                "pinning the saved sparse result. Inspect completion_return.pending; pass sparse_request only when "
                "the whole selected bundle is present. Never restart the original budget as a new plan."
                " Supply adsorption_study alongside the electronic dataset to verify energy differences and infer target and labels from ml_handoff."
                " Element handoff defaults to element holdout. predict_grouped_v1 accepts optional grid_rows from electronic grid_check to replay coarser DOS moments."
                " Both regressions support leave_out_by=parent_id, material_id, element or material_class, optional select_k by training-fold absolute Pearson correlation and permutation_repeats (0-100) on equal-size held-out groups. Reload reports feature-range and nearest-neighbor support."
                " Optional model_family=xgboost, lightgbm or catboost fits installed CPU backends with the same split and grouped calibration. Their version-pinned native model data support reload and explicit local_sample_ids for native Tree SHAP."
                " With grouped_regression_v1 and model_family=sissopp, add top-level sissopp_inspection={}"
                " for training-only input hashes without invoking SISSO++. Set partition to a zero-based fold"
                " or final and include_inputs=true for training.csv, sisso.json and sample mapping."
                " Optional report checks a pinned project .dat against expected_input_sha256 and a unit-checked"
                " formula; evaluate_withheld=true compares a fixed formula on omitted rows, never refits."
                " For a final report only, report.export_formula=true includes a formula artifact for"
                " predict_grouped_v1 and the complete labeled request. No solver or holdout scoring implied."
                " For model_family=pysr supply symbolic operators, complexity and iteration settings. It requires offline pinned Julia and an external evidence root. For model_family=sissopp supply the sissopp options for a one-descriptor fit using a server-configured, SHA-256-pinned SISSO++ 1.2.6 executable. The Fortran SISSO remains an external workflow. Both formula artifacts replay without their training runtime."
                " Optional tuning runs Optuna within each outer training fold. Inner-fold feature selection never sees its validation labels. Each trial averages connected-group MAEs within folds. A request time budget can return a partial tuning_checkpoint and digest; pass them as tuning.resume and tuning.expected_resume_sha256 with the same training inputs. n_trials is the total per study. Calibration/test labels cannot determine selected parameters."
                " screen_static_results_v1 replays one pinned MLIP draw (screen_request={receipt_path,"
                "expected_file_sha256}) with static_results={evidence_kind,samples} keyed by candidate ID. "
                "Alternatively static_results={evidence_kind,result_refs} maps selected IDs to retained VASP "
                "collection event refs, not latest task names. With unavailable='project_tasks', pass result_refs={} "
                "to locate current collection refs before review. "
                "Review parsed settings; bind expected_settings_hash and confirmed_valid_ids before comparison."
                " Inspect observed_miss_relaxation_previews for original geometry, static XML evidence and "
                "a separate read-only VASP relaxation preview_call for each observed challenger."
                " Optional validation_follow_up={remaining_slots,unavailable} previews unfinished checks first, "
                "then targeted same-stratum misses separately from training and the original sample."
                " Use unavailable='project_tasks' for a read-only project static task check by exact POSCAR hash,"
                " or supply a reviewed candidate status map."
                " vasp_trajectory_labels_v1 reads hash-pinned project XML and OUTCAR for selected one-based"
                " ionic steps. Optional oszicar={path,sha256} checks aligned relaxation F against the"
                " PV-corrected energy. Review steps and revision_request before ml_train_mlp; no training or submission."
                " electronic_table_v1 reads a pinned electronic-post detailed JSON (receipt_path, "
                "expected_file_sha256); optional ordered samples and features select up to 8192 cells. "
                "Inspect export.content, source_status, issues and missing reasons. Partial data remain review only."
                " grouped_parity_v1 checks stored tree or symbolic regression predictions without refit: project JSON"
                " receipt_path, expected_file_sha256, scope=out_of_fold or independent_test, optional"
                " evaluation_weights within groups and export_format=csv or svg. Returns model and median errors."
                " With expected_formula_sha256=original artifact_sha256 and independent_test, explicitly"
                " recompute a saved final SISSO++ or PySR formula only, not a fold fit or external run."
                " With one original grouped CSV model and checked source_table use export_format=aligned_csv"
                " to retain primary order, separate evaluated and candidate predictions, and leave missing labels blank."
                " For a saved sparse_multiobjective_v1 panel specify layer by exact key with scope and optional export/plot;"
                " inspect missing_labels and worst_samples without refitting or inferring missing targets."
                " For independent_test only, intervals reports retained diagnostic bounds and unweighted"
                " coverage by row and complete test group, not recalibration. Inspect interval_status in CSV."
                " Optional compare_to={receipt_path, expected_file_sha256} pairs two stored predictions"
                " by sample ID with the same target, dataset and folds; reports primary minus comparator"
                " absolute errors. Do not combine with linear_feature."
                " For one matrix feedback append or mixed EMT promotion use feedback_round=true with the current"
                " receipt, compare_to the direct parent, scope=independent_test. Not a fresh blind test."
                " For mixed CSV, also pin feedback_evidence to the prediction result with emt_feedback."
                " Inspect feedback_round.observed_improvement and model_driven_expansion before budgeting more."
                " SVG plot=absolute_error compares absolute model errors on x against the second model"
                " or requested linear / default median baseline errors on y."
                " Optional linear_feature fits one prespecified training-only linear reference per fold, "
                "using the training mean on constant features. The stored estimator is never refitted."
                " Read transfer for distinct parent overlap, element occurrence, and ranges of model and linear inputs."
                " transfer.unseen_by_element ranks measured unseen elements by group MAE vs each train median;"
                " plot=absolute_error with export_format=svg shows the worst ten. No error estimate for unlabelled metals."
                " For one stored regression add prospective_candidates (sample_id, element, parent_id, material_id,"
                " rotation_group, selection_basis=predeclared/error_directed/unknown) for prospective_review only."
                " Instead of inline identities, prospective_candidates={csv_path,expected_file_sha256} accepts the same"
                " fields in up to 128 unlabeled CSV rows; require sample_id and element, no scores or targets."
                " Pass prospective_review.prospective_guard to ml_train_rank_candidates for a new-parent training round."
                " 补算验证模型时, 同母体换位点、按误差定向补算都不是新金属盲测。"
                " Check parent_diagnostics and original request indices. Optional review={limit,min_absolute_error,label_tolerance} "
                "returns a short review CSV in review.export: threshold hits or declared repeat spread in target units. "
                "Review only; no label decisions or score changes. Optional source_table "
                "{csv_path, expected_file_sha256} rechecks the training CSV for record locators."
                " For predict_grouped_v1 artifact may instead be {receipt_path, expected_file_sha256}:"
                " read a project-local JSON training receipt (up to 32 MiB, grouped random forest or checked SISSO++/PySR formula)."
                " With that receipt candidates may be {csv_path, expected_file_sha256, target} plus "
                "the original features. Include sample_id and a <name>_unit column per descriptor. "
                "For a saved tabular formula only, omit features to reuse the full original order. See"
                " candidate_table.formula_columns for xN aliases. Keep domain-only columns in the CSV. "
                "Set candidates.from_training_table=true to reread the original mixed CSV and restore"
                " its feature order. Optional candidates.export_format=csv exports this page with source"
                " records, target units and descriptor support under candidate_table.export. "
                "Use compact=true with CSV export for the table without duplicate row arrays. "
                "With cache_policy=use, hit or coalesced pages do not run prediction again. "
                "Independent candidate CSVs may pair poscar_path with poscar_sha256 and reference with settings_hash. "
                "Keep declared structure_sha256, element and species. With supported_only and no interval_contexts "
                "reuse complete CSV context; conflicts with manually supplied metadata withhold that interval only. "
                "candidates.review_sample_ids returns project-only lookup and training neighbors; never exports local paths. "
                "Set candidates.review_only=true instead of paging for those IDs only; cache_policy=use "
                "can reuse the same full pool in one running process. "
                "Report parent and training/holdout links separately from domain; predictions only."
                " Keep expected_sha256 pinned to the exported model. Recheck labels and partitions without fitting."
                " For exported grouped random forests, predict_grouped_v1 local_sample_ids returns"
                " additive tree_path contributions, model and label context, and descriptor support without refitting."
                " These describe the prediction, not SHAP, chemical causality or independent validation."
                " feature_explanation_v1 can use local_attribution=tree_shap for explicit local_sample_ids when SHAP is installed."
                " Use include_group_errors and group_error_offset to inspect primary-scope model and baseline error by connected group in target units."
                " Optional dataset accepts vasp.electronic.dataset.v1 alongside its feature_matrix and task-bound labels."
                " Equal matched structure_sha256 values link folds without merging labels; inspect the parity CSV."
                " For a feedback batch with an intact adsorption_study, labels='completed_from_study'"
                " selects explicitly completed outcomes reported in that round, retaining all evidence checks."
                " Supply additional_batches of the same columns before splitting. For replay use matching datasets and feature_matrices."
                " In predict_grouped_v1, feature_matrices also accepts ordered saved electronic result references"
                " ({receipt_path, expected_file_sha256} per batch) instead of inline matrices and datasets."
                " export_model returns a data-only JSON artifact. Use predict_grouped_v1 with artifact,"
                " independently retained expected_sha256 and matching feature_matrix or features and candidates."
                " Set page_size to page candidate records, reuse page.pool_sha256 as expected_pool_sha256 with the complete input for the next page."
                " Pin page.prediction_sha256 as expected_prediction_sha256 to detect changed prediction records on replay."
                " Pin page.analysis_sha256 as expected_analysis_sha256 to detect changed full screening or acquisition results."
                " Optional cache_policy=use reuses validated predictions for the same complete input in the current process. refresh recomputes and discard evicts the analysis."
                " Check candidate_table.training_context_summary separately from numeric descriptor support."
                " On saved CSV pools interval_policy=transfer_supported_only also requires the training element"
                " and, if declared, its joint material class. Follow-up can separately set require_training_context=true."
                " Use interval_policy=supported_only with per-ID interval_contexts for reference, settings_hash, element and species. Unsupported candidate bounds are withheld."
                " For energy screening supply task_id, settings_hash and reference per training label."
                " For provenance-bound labels also supply matching per-row label_evidence for numeric DFT references."
                " Keep sample, task, observation and group IDs exact and trimmed. "
                " max_tree_std is an inclusive population spread limit in target units."
                " Reuse the artifact with feature_matrices and screen.rows matching each new candidate."
                " Lower eV is better within each comparison_group. Optional screen.draw samples rejects."
                " For a bound single-target electronic matrix use acquisition.rows=review_csv to get"
                " a full editable selection_sheet without selecting. Reuse the settings with rows={csv_path,"
                " expected_file_sha256} after sorting, entering prices and marking explicit picks with x."
                " For matrix feedback without adsorption_study fill selection_sheet.response_sheet.csv;"
                " supply its updated {csv_path,expected_file_sha256} as feedback.outcomes with the same plan."
                " Attach the matching descriptor batches without labels, one source per measured sample."
                " Set new_batches to their count or 0 for status only."
                " Optional acquisition selects a diverse subset under an explicit budget using tree spread. selection_mode=pareto accepts explicit minimize/maximize objectives over prediction, supported tree_std and cost and returns deterministic non-dominated fronts."
                " For electronic models inspect domain.seen_structure and acquisition.electronic_review."
                " Protect holdout structures; only assess observation repeats under declared label reference and settings."
                " For acquisition.selection_mode=bayesian set acquisition.bayesian.direction. The artifact must opt in via export_bayesian_reference, which includes train-only descriptors and labels for representative groups."
                " Optional acquisition.manual_sample_ids or selection.manual_sample_ids fixes this round's exact"
                " ordered subset without replacements. Preserve the full priced pool. Budget, count, group and"
                " eligibility checks still apply; inspect selected_predictions and retain the new plan digest."
                " On reentry set acquisition.exclude_candidates or multiobjective selection.exclude_candidates"
                " to current pool sample IDs still pending, disputed or awaiting failure review."
                " For a subsequent fit supply feedback with the selected plan, its trusted digest,"
                " and new labelled additional_batches. Preserve the original split and request."
                " For a later additional batch, combine the target feedback.descriptor_inputs entry"
                " with new labels instead of repeating the same inline descriptor matrix and dataset."
                " Keep the full earlier source batch in that target. Not for adsorption_study."
                " With acquisition or joint selection, top-level selection_structures takes the original DOS"
                " workdir and samples plus explicit preview settings. Its receipt binds each selected POSCAR"
                " to canonical and read-only VASP preview calls, never execution."
                " For candidates.follow_up inspect candidate_table.budget_guidance before further calculations:"
                " fixed-test baseline stops are advisory; the training-only review list is unchanged."
                " For candidates.follow_up set selection_structures.samples=mixed_csv, workdir and"
                " expected_plan_sha256 from candidate_table.follow_up, with relative poscar_path and"
                " exact POSCAR structure_sha256 in the original training CSV."
                " For matching neutral periodic ASE_EMT energy labels only, selection_structures.emt_feedback"
                " accepts prepare or a pinned sample-ID map of successful local EMT screen results."
                " For a partial batch supply {results, deferred:{id:missing|quarantined}}; "
                "finish with {results,partial_round:{before,after,feedback}} on the original plan."
                " Or supply {reuse_round:{before,after,feedback}} with three pinned files for an accepted"
                " mixed EMT round covering the new shortlist. No reuse of raw expired screens."
                " Check emt_feedback.csv_preview; no execution or writing by this tool."
                " Include additional_sources for other DOS workdirs; multiple batches rehash only selected XML."
                " For same-pool matrix or joint feedback, add feedback.next_round={} to carry holds and"
                " unallocated budget forward. Reuse receipt.next_round.parameters with the original rows"
                " and updated model only when ready. For unchanged single-target worksheet prices, rows may"
                " reuse the confirmed {receipt_path,expected_file_sha256,expected_plan_sha256} without picks."
                " Supply budget={cost_unit,total,spent,reserved}"
                " for refreshed charges; retry_failed releases explicit failures only across all targets."
                " multiobjective_matrix_v1 binds several measured targets to the same matrix and held-out identities. "
                " 已审核 VASP 吸附能预测表,留出金属的全部晶面和位点再评估。单目标 grouped_regression_v1 用 "
                "leave_out_by=element;复查 grouped_parity_v1 的 transfer.element_rows,随机混分不是跨金属验证。"
                " 催化剂新元素外推须按金属留出。预测未见金属的吸附能,检验训练模型的泛化: 留一金属交叉验证时,同种金属跨晶面不是对新金属的独立验证。"
                "稀疏多目标入口的单金属体系用相同 material_id 关联该金属所有晶面和位点,声明 element,整体留出。逐层核对 oof 和 test 的"
                " element_transfer;seen 是已见元素,unknown 不能证明未见。金属吸附能补算不按活性排名。"
                "用 needs_labels 区分 C/H/O/N 描述符和中间体缺项。"
                "completion.selected 只列训练组可负担的整套补算。勿挪用留出集或把缺值填零。"
                " To review a saved sparse panel after returns, including an unevaluable model, send only "
                "operation=sparse_multiobjective_v1, previous_panel={receipt_path,expected_file_sha256}, "
                "review_only=true. Check label_inventory, expansion and retained_plan; no refit or new budget."
                " sparse_multiobjective_v1 fits observed target/fidelity layers on shared subject groups. "
                "For structure-aware groups supply feature_matrix with dataset or its pinned electronic result. "
                "Do not supply placeholder group, method or observation IDs. "
                "Set subjects[].reaction_context to bind every layer and its completion to the declared "
                "facet, site, conditions and stoichiometric basis. Omit it for deliberately distinct contexts. "
                " Reports unscorable layers, grouped errors, paired baselines and measured-only Pareto ranks. "
                " For multiple objectives compare joint_test.blind_front predicted vs measured IDs and precision "
                "on fully labelled test subjects; no hits means hold even with low MAE. "
                " Optional completion={budget:{cost_unit,total,spent,reserved},layer_costs,max_parents} "
                "reviews cheapest missing training bundles without model ranking. For a complete return "
                "set previous_panel={receipt_path,expected_file_sha256}; repeat the same subjects, layer "
                "definitions and budget with only new observations and their per-layer completion_key."
                " To check an open plan for renamed held-out or duplicate geometry, repeat the original "
                "inline request with previous_panel and completion_extxyz mapping every sample_id to an "
                "absolute project-local single-frame ExtXYZ file with explicit PBC matching source_sha256. "
                "Review conflicts before any DFT work. No refit."
                " For read-only single_points previews instead repeat the original inline-feature request with "
                "previous_panel and completion_preview={slabs,adsorbates,existing,distance_angstrom,kpoints}. "
                "Use LocalStructureSnapshot arrays: pin slab.content_sha256 as subject.source_sha256 before planning, "
                "guest.structure_id=Eads-<ordered symbols> matching target.name, guest atom 0 as anchor. "
                "Map known completion keys to in_flight or receipt in existing ({} if none)."
                " Optional completion_preview.emt_screen=[] groups alternative guest snapshots of the same ID "
                "per missing label. Review each screening_call separately. Replay with emt_screen set to a list of "
                "{receipt_path,expected_file_sha256} for the saved local results to obtain one static preview "
                "per screened slot. No EMT score becomes a label. To reconcile prior scores with newly "
                "closed or in-flight slots, keep the original completion budget and pass completion_preview."
                "current_budget={cost_unit,total,spent,reserved} including those charges, plus existing. "
                "Held slots emit no calls. expired_emt retains input poses only, not scores."
                " For a frozen-slab static return set completion_preview.adsorption_return to a pinned "
                "{receipt_path,expected_file_sha256} of the adsorption_table_v1 request. Use selected_candidate_id "
                "as adsorbed.task_id. Inspect completion_return before reusing its sparse request."
                " For a read-only new-metal split audit before fitting use sparse_multiobjective_v1 with only "
                "metal_split_csv={csv_path,expected_file_sha256}: formula (bare substrate), facet, split; "
                "optional sample_id, material_id, element, site. Check split_overlap, fragmented_material_ids and issues."
                " For separate single-metal OH/OOH adsorption targets use sparse_multiobjective_v1 with "
                "adsorption_csv (csv_path, expected_file_sha256, method, kind, settings_hash, fidelity, "
                "references keyed per objective, optional descriptor_tables joined by sample_id), "
                "features, objectives and seed. Optional completion={budget,layer_costs,max_parents} plans "
                "only missing training bundles; see completion.adsorption_sources for CSV rows and references. "
                "To return planned cells pin previous_panel, repeat the unchanged completion and update "
                "the full adsorption_csv. If completion_return.pending is nonempty keep the original plan; "
                "do not refit or resubmit. For a completed adsorption CSV return use review_only=true, "
                "previous_panel=updated and compare_to=direct parent. Inspect adsorption_comparison.layers "
                "for reused test errors, not new validation. See sparse-multiobjective.md. No species subtraction."
                " For paired adsorption columns (配对吸附能表), use sparse_multiobjective_v1 with features, "
                "seed, energy_contrast and contrast_csv instead of subjects/layers. CSV: sample_id,material_id,"
                "element,parent_id,rotation_group,task_id,source_sha256,split,facet,site,conditions,"
                "stoichiometric_basis, named features and both branch keys, each numeric column plus its "
                "_unit. Blank branch = missing. One material_id per element. Declarations only, not verified DFT."
                " For an unlabelled new metal leave both target cells empty in a train row. Inspect "
                "energy_contrast.unlabelled_predictions by ID: forest vs Ridge sign, per-branch training_element_status "
                "and outside_features. Not validation, measured rankings or kinetic selectivity."
                " Check table_audit.missing_branches. To refit only after filling blank training targets, "
                "repeat contrast_csv with the complete updated table and previous_panel pinned to the prior "
                "receipt. Inspect added and retained_count. Existing observations and splits cannot change."
                " Optional energy_contrast compares left minus right in eV when both energy_kind and each"
                " paired observation reaction_context match. Supply degeneracy_ev before evaluation;"
                " omit objectives to disable ranks. Inspect energy_contrast.facet_review for same-material "
                "branch switches, sign errors and unresolved facets by sample ID. Not a new budget. "
                "On review_only with a saved contrast CSV, set contrast_material_id to trace paired labels, "
                "CSV record numbers and sign errors. Optional source_table={csv_path,expected_file_sha256} "
                "checks the original bytes. Request separately from budget review. "
                "For nested contrast CSV panels use review_only with previous_panel (extended) and compare_to "
                "(baseline pin). Append descriptors only; keep samples, folds, labels and estimator fixed. "
                "Use contrast_comparison.oof for selection, test for audit only. Under unlabelled compare "
                "training-pool directions. With contrast_completion_budget check affordable_alone instead "
                "of (not in addition to) coverage. Agreement is not validation. "
                "For relaxed returns bind contrast_endpoints to pinned VASP assessments by sample and branch; "
                "pass the same receipts to CSV refit. For one NOH or NHO use initial_preflight_path and"
                " initial_preflight_sha256 (saved structure_adsorption_preflight result) instead of manual"
                " contact and H pairs. Initial identity only; final assessment is still required."
                " After endpoint review, every new CSV label in later rounds also needs endpoint evidence."
                " If any new branch is excluded, inspect endpoint_review; "
                "no partial fit or label edits. "
                "For a single previous_panel with review_only and updated contrast_csv, inspect contrast_returns.rows"
                " for eligible_layers, excluded_layers and original forest/Ridge predictions. Review budget separately."
                " Before refit, compare both archived predictions with a filled contrast_csv in review_only "
                "with previous_panel and compare_to, no budget; inspect contrast_comparison.returns. "
                "For missing paired CSV branches add contrast_completion_budget={cost_unit:covered_states,"
                "total,spent,reserved} to review_only. Read contrast_completion.selected, potential_new_pairs "
                "and potential_completed_facets. With one panel, direction_review compares forest and Ridge "
                "directions for blank training pairs against degeneracy_ev and descriptive test errors. "
                "Add pinned source_table to bind contrast_completion.selected_sources to original training rows, not geometry. "
                "For opposite resolved signs only set contrast_completion_budget.priority=opposite_only."
                " This replaces coverage using the same balance, one blank training pair per family;"
                " check selected and in_challenge_plan. No split changes or validation claims."
                " Optional task_receipts in that budget restrict continuation to "
                "named pairs. Include current charges once. Failed attempts require review, not retries. "
                "Training blanks only; no promised accuracy gain. "
                "For a saved contrast without completion, add contrast_review_budget={cost_unit:covered_states,"
                "total,spent,reserved} to review_only=true. contrast_review.selected audits existing labels "
                "in four-state training bundles only, not held-out groups or missing labels. "
                "For a raw-unit linear comparison only set"
                " energy_contrast.include_ridge_equations=true. Replay slopes against ridge_inputs, check "
                "training_bounds and training_element_status; compare macro_ridge_mae with macro_training_mean_mae "
                "on held paired differences. For collinearity inspect design_status and layer training_design; "
                "checked means numerical replay only, not interpretable coefficients, activity or selectivity."
                " For predict_multiobjective_v1, bundle also accepts {receipt_path, expected_file_sha256} for a"
                " saved multiobjective_matrix_v1 fit (forest or formula). Keep the original expected_bundle_sha256."
                " predict_multiobjective_v1 scores one common pool and ranks target objectives with explicit thresholds, costs and optional supported interval endpoints. "
                "Diversity uses joint training ranges. Set outside=exclude to require feature support for every target. "
                " blind_objectives also reports observed all-target interval coverage by independent group. "
                " A partial multiobjective tuning receipt names the target to resume. "
                " Optional disagreement compares a digest-pinned model for the same target and frozen dataset to prioritize within Pareto fronts. "
                " Verify the Pareto front with BoTorch or Optuna and resume feedback using its plan digest. "
                " For cost-aware batch acquisition set selection.bayesian with one native-unit hypervolume reference per target and a seed. "
                " Export train-only Bayesian references for all targets. BoTorch ranks incremental noisy expected hypervolume improvement per cost. "
                " Use selection.front_mode=summary for a front count and digest with per-candidate membership on detail pages. "
                " Use next_round.open_by_plan for outstanding sample IDs per target and originating plan,"
                " even after budget exhaustion."
                " For a late result on a continued pool, keep feedback.previous unchanged and append the"
                " label with a completed outcome for its earlier running or pending sample and target."
                " Report late failed/disputed outcomes without labels. Verify late_from_plan against"
                " the original plan; no second selection cost is added until a retry is selected."
                " Feedback can retain disputed outcomes without admitting their labels. "
                " compact=true omits individual predictions in screening and acquisition summaries."
            ),
            input_schema=_evaluation_schema(),
            handler=ml_train_evaluate_predictions,
            annotations=_preview_annotations(),
        ),
        ToolSpec(
            name="ml_train_rank_candidates",
            description=(
                "候选排序: 按已有分数和预算生成选样建议。不运行模型或提交任务。 "
                "按金属盲测只补训练域: 验证域和未见元素须按候选归属加入 round_budget.exclude_candidates。 "
                "Revalidate a full project evaluation_request and rank caller-supplied candidate "
                "scores using the established ML proposal contract. Return a replayable JSON "
                "snapshot without training, inference, saving or queueing tasks. "
                "request contains bridge parameters without training_preview; it is derived here. "
                "Use exact, trimmed, printable non-placeholder candidate_ref keys and model references. "
                "top_k cannot exceed the original pool. Use separate score and uncertainty fields. "
                "Never use prediction as uncertainty. Preserve real zeroes and omit unknown uncertainty. "
                "Before ranking, skip rows with eligible=false, failed or unknown status, "
                "nonempty blockers or conflicting verification flags. Partial batches require explicit "
                "success status per retained row. See snapshot.bridge.eligibility_exclusions. "
                "source_status and SCF flags may veto a score. holdout=true protects the parent. "
                "Match parent_id and parent_ref aliases including identity_refs to real budget parent IDs. "
                "For imported exclusions pass both candidate_predictions and its exact benchmark_payload. "
                "For new parents of training elements only, pass top-level prospective_guard from grouped_parity_v1 "
                "CSV review, request.candidate_pool_ref=prospective_review.candidate_pool_ref and full matching candidate_ref/parent_ref "
                "scores and costs. With imported candidate_predictions keep its original candidate_pool_ref; "
                "use the returned prospective_guard including review_ref. Match candidate_ref to sample_id, "
                "parent_ref or parent_id, material_id, rotation_group and element on the full original pool. "
                "Reopens pinned inputs; adds linked, unresolved, unseen-element and reserved "
                "families to round_budget.exclude_candidates. Snapshot replay preserves exclusions, not a fresh audit. "
                "Optional request.round_budget limits cost and new parents, skips missing uncertainty, "
                "excludes held_out_parent_refs (not whole elements) and can rank by prediction target. Match objective.unit to target_spec.unit, "
                "model_output_contract.target_unit, imported target_unit or each candidate_scores[].unit. "
                "No implicit conversion. Resource and acquisition score units are separate. "
                "Use a separate stability.evidence_ref, not the model, benchmark or ranking evidence. "
                "Check snapshot.bridge.round_decision.stop_reason "
                "before proposing work. Costs and independent confirmation are caller-reported. "
                "Explicit artifact_read_root admits historical model/prediction files, never sources/pools."
            ),
            input_schema=_artifact_scope_schema(_ranking_schema(restore=False)),
            handler=ml_train_rank_candidates,
            annotations=_preview_annotations(),
        ),
        ToolSpec(
            name="ml_train_validate_ranking",
            description=(
                "复核排序: 从已保存的排序快照和摘要重放候选建议。 "
                "Restore a project ranking JSON snapshot, verify its SHA-256 and rederive "
                "the full bridge/proposals. Attached prediction evaluations also reverify "
                "project-local sources; external artifacts require artifact_read_root redeclared on replay. "
                "Previews without evaluations retain historical replay. "
                "已导入的预算排名可传 selection_structures={prospective_guard,periodic_boundary_flags,kpoints}, "
                "复查同源排除和入选 POSCAR, 返回只读静态预览参数; 原身份列须含 poscar_path 和 structure_sha256。 "
                "Optional selection_structures.static_results={expected_handoff_sha256,evidence_kind,samples} "
                "rechecks returned XMLs by candidate ID with task_id=campaign_task_ref, path, source_sha256. "
                "Signed selected-only residuals require total_energy in eV/cell and frozen training "
                "target_unit, reference=vasp.final_energy.v1 and matching settings_hash. "
                "Neither path authenticates model execution or scientific validity."
            ),
            input_schema=_artifact_scope_schema(_ranking_schema(restore=True)),
            handler=ml_train_validate_ranking,
            annotations=_preview_annotations(),
        ),
        ToolSpec(
            name="ml_train_prepare_inputs",
            description=(
                "Prepare a read-only ML input preview from a frozen project-local dataset. "
                "Assist/reproducible modes only; omitted request execution_mode uses "
                "the active route. No training, dispatch, writes or scientific qualification. "
                "The current helper has no training execution backend."
            ),
            input_schema=_preview_schema(evaluation=False),
            handler=ml_train_prepare_inputs,
            annotations=_preview_annotations(),
        ),
        ToolSpec(
            name="ml_train_evaluation_preview",
            description=(
                "Recheck project ML inputs and package preview metrics, optionally recomputed "
                "from a complete prediction_evaluation receipt, "
                "with frozen data, group and budget bindings. Does not train, dispatch, evaluate a model "
                "or write results. The input preview mode must match the active project route. "
                "Explicit artifact_read_root admits historical model/prediction files, never dataset sources."
            ),
            input_schema=_preview_schema(evaluation=True),
            handler=ml_train_evaluation_preview,
            annotations=_preview_annotations(),
        ),
        ToolSpec(
            name="ml_train_profile",
            description="Return audited ML training helper availability.",
            input_schema=object_schema({}),
            handler=ml_train_profile,
        ),
        ToolSpec(
            name="ml_train_mlflow_version",
            description="Probe MLflow version in the audited main Python environment.",
            input_schema=object_schema(
                {"timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300}}
            ),
            handler=ml_train_mlflow_version,
        ),
        ToolSpec(
            name="ml_train_create_run_manifest",
            description="Create a planned training manifest JSON file; does not train or dispatch a run.",
            input_schema=object_schema(
                {
                    "output_path": {"type": "string"},
                    "run_name": {"type": "string"},
                    "dataset_ref": {"type": "string"},
                    "model_name": {"type": "string"},
                    "parameters": {"type": "object"},
                },
                required=["output_path", "run_name"],
            ),
            handler=ml_train_create_run_manifest,
        ),
        ToolSpec(
            name="ml_train_inspect_metrics",
            description="Inspect unique, finite numeric metrics in a JSON object or its metrics field.",
            input_schema=object_schema(
                {
                    "path": {"type": "string"},
                    "required_metrics": {"type": "array", "items": {"type": "string", "minLength": 1}},
                },
                required=["path"],
            ),
            handler=ml_train_inspect_metrics,
        ),
        ToolSpec(
            name="ml_train_checkpoint_summary",
            description="Summarize checkpoint files under a directory.",
            input_schema=object_schema(
                {"checkpoint_dir": {"type": "string"}, "glob": {"type": "string"}},
                required=["checkpoint_dir"],
            ),
            handler=ml_train_checkpoint_summary,
        ),
    ]


def _preview_annotations() -> JsonDict:
    return {
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    }


def _preview_schema(*, evaluation: bool) -> JsonDict:
    model = MlTrainingEvaluationPreviewRequest if evaluation else MlInputObjectPreviewRequest
    schema = _dataset_schema("request", model)
    if not evaluation:
        properties = schema["properties"]["request"]["properties"]
        # Authority belongs to the router, never to an embedded caller context.
        properties.pop("decision_context", None)
        properties["execution_mode"] = {
            "type": "string",
            "enum": [ExecutionMode.ASSIST.value, ExecutionMode.REPRODUCIBLE.value],
            "description": "Omitted mode inherits the active project route.",
        }
    return _artifact_scope_schema(schema) if evaluation else schema


def _evaluation_schema() -> JsonDict:
    schema = _artifact_scope_schema(_dataset_schema("request", MlPredictionEvaluationRequest))
    props = schema["properties"]
    variants = [props["request"]]
    endpoints = {"type": "array", "minItems": 1, "maxItems": 32, "items": {
        "oneOf": [ContrastEndpoint.model_json_schema(), PreflightEndpoint.model_json_schema()],
    }}
    for model in (
        GroupedRegression, EmtRefit, MatrixRegression, StudyRegression, PredictGrouped, FeatureExplanation, GroupedParity, ElectronicTable, VaspTrajectoryLabels, ScreenStaticResults,
        MultiobjectiveFit, MultiobjectivePredict, SparseMultiobjective, SparseAdsorptionTable, ContrastTable, AdsorptionTable, ReviewedAdsorptionTable, AdsorptionPanel,
    ):
        regression = _dataset_schema("request", model)
        if model in (GroupedRegression, PredictGrouped):
            grouped_props = regression["properties"]["request"]["properties"]
            key = "rows" if model is GroupedRegression else "candidates"
            table = _dataset_schema("request", GroupedCsv if model is GroupedRegression else CandidateCsv)
            regression["$defs"].update(table["$defs"])
            grouped_props[key] = {"oneOf": [grouped_props[key], table["properties"]["request"]]}
        body = regression["properties"]["request"]
        if model in (MatrixRegression, StudyRegression):
            body["properties"]["status_model"] = SavedRegression.model_json_schema()
        if model is StudyRegression:
            # One pinned source replaces every inline electronic attachment. When
            # there is no study the ordinary converter still requires labels and target.
            fields = {k: v for k, v in body["properties"].items() if k not in ("dataset", "adsorption_study")}
            fields["feature_matrix"] = SavedElectronic.model_json_schema()
            variants.append(dict(
                body, properties=fields, title="SavedElectronicRegression",
                required=[k for k in body["required"] if k != "adsorption_study"],
            ))
        if model in (PredictGrouped, MultiobjectivePredict, MultiobjectiveFit, SparseMultiobjective):
            fields = (regression["$defs"]["MatrixRegression"] if model is MultiobjectiveFit else body)["properties"]
            fields["feature_matrix"] = {"oneOf": [fields["feature_matrix"], SavedElectronic.model_json_schema()]}
        if model in (SparseMultiobjective, SparseAdsorptionTable, ContrastTable):
            body["properties"]["previous_panel"] = SavedRegression.model_json_schema()
        if model is ContrastTable:
            body["properties"]["contrast_endpoints"] = endpoints
        if model is SparseMultiobjective:
            variants.append(dict(
                type="object", title="MetalSplitAudit", additionalProperties=False,
                properties=dict(operation={"const": "sparse_multiobjective_v1"}, metal_split_csv=CsvReference.model_json_schema()),
                required=["operation", "metal_split_csv"],
            ))
            contrast_budget = ContrastCompletionBudget.model_json_schema()
            regression["$defs"].update(contrast_budget.pop("$defs"))
            variants.append(dict(
                type="object", title="SparsePanelReview", additionalProperties=False,
                properties=dict(operation={"const": "sparse_multiobjective_v1"}, review_only={"const": True},
                                previous_panel=SavedRegression.model_json_schema(),
                                compare_to=SavedRegression.model_json_schema(),
                                contrast_material_id={"type": "string", "minLength": 1},
                                source_table=CsvReference.model_json_schema(),
                                contrast_csv=ContrastCsv.model_json_schema(),
                                contrast_endpoints=endpoints,
                                contrast_completion_budget=contrast_budget,
                                contrast_review_budget=AcquisitionBalance.model_json_schema()),
                required=["operation", "previous_panel", "review_only"],
            ))
            body["properties"]["completion_extxyz"] = dict(
                type="object", minProperties=1, maxProperties=128, additionalProperties={"type": "string"},
            )
            preview = _dataset_schema("completion_preview", SparsePreview)
            regression["$defs"].update(preview["$defs"])
            body["properties"]["completion_preview"] = preview["properties"]["completion_preview"]
        if model is PredictGrouped:
            fields = body["properties"]
            fields["feature_matrices"] = {"oneOf": [
                fields["feature_matrices"],
                {"type": "array", "minItems": 1, "items": SavedElectronic.model_json_schema()},
            ]}
            acquisition = regression["$defs"]["Acquisition"]["properties"]
            acquisition["rows"] = {"oneOf": [
                acquisition["rows"], {"const": "review_csv"}, CsvReference.model_json_schema(), SavedPricePool.model_json_schema(),
            ]}
        if model in (PredictGrouped, MultiobjectivePredict):
            key, ref = ("artifact", SavedRegression) if model is PredictGrouped else ("bundle", SavedJointRegression)
            body["properties"][key]["oneOf"] = [
                {"not": {"required": ["receipt_path"]}}, ref.model_json_schema(),
                *([SavedSparseLayer.model_json_schema()] if model is PredictGrouped else []),
            ]
        schema["$defs"].update(regression["$defs"])
        variants.append(regression["properties"]["request"])
    feedback = schema["$defs"]["AcquisitionFeedback"]["properties"]
    feedback["outcomes"] = {"oneOf": [feedback["outcomes"], CsvReference.model_json_schema()]}
    feedback["plan"] = {"oneOf": [
        {**feedback["plan"], "not": {"required": ["receipt_path"]}},
        SavedPrediction.model_json_schema(),
    ]}
    props["request"] = {"oneOf": variants}
    inspection = _dataset_schema("sissopp_inspection", SissoppInspection)
    schema["$defs"].update(inspection["$defs"])
    props["sissopp_inspection"] = inspection["properties"]["sissopp_inspection"]
    handoff = _dataset_schema("selection_structures", SelectionStructures)
    schema["$defs"].update(handoff["$defs"])
    props["selection_structures"] = handoff["properties"]["selection_structures"]
    return schema


def _artifact_scope_schema(schema: JsonDict) -> JsonDict:
    # Registrations opt in individually; the shared ranking schema remains
    # unchanged for downstream callers that have not admitted this read scope.
    schema["properties"]["artifact_read_root"] = {
        "type": ["string", "null"],
        "minLength": 1,
        "description": (
            "Optional explicit absolute artifact directory within CHEM_COMPUTE_EVIDENCE_ROOT; "
            "no symlinks, traversal or source-tree overlap. Historical model/prediction uri "
            "reads only; source_path and candidate pools remain project-local. Redeclare on replay."
        ),
    }
    return schema


def _artifact_read_scope(arguments: JsonDict) -> Path | None:
    value = arguments.get("artifact_read_root")
    if value is None:
        return None
    try:
        if not isinstance(value, str) or any(ord(c) < 32 or ord(c) == 127 for c in value):
            raise ValueError("invalid artifact directory")
        return worker_artifact_read_root(Path(value))
    except (ValueError, OSError) as exc:
        raise AuthorizationTicketRootPolicyError("ml_artifact_read_scope_invalid") from exc


def _artifact_scope_result(scope: Path | None) -> JsonDict:
    return {} if scope is None else {"artifact_read_root": str(scope)}


def _ranking_schema(*, restore: bool) -> JsonDict:
    if restore:
        schema = _dataset_schema("snapshot", MlRankingSnapshot)
        schema["properties"]["snapshot_sha256"] = {"type": "string", "pattern": "^[0-9a-f]{64}$"}
        schema["required"].append("snapshot_sha256")
        selection = _dataset_schema("selection_structures", RankingSelection)
        schema["properties"]["selection_structures"] = selection["properties"]["selection_structures"]
        schema["$defs"].update(selection["$defs"])
        return schema
    schema = _dataset_schema("request", MlActiveLearningBridgeRequest)
    request = schema["properties"]["request"]
    request["properties"].pop("training_preview")
    request["required"].remove("training_preview")
    evaluation = _dataset_schema("evaluation_request", MlTrainingEvaluationPreviewRequest)
    schema["properties"]["evaluation_request"] = evaluation["properties"]["evaluation_request"]
    schema["required"].append("evaluation_request")
    schema["$defs"].update(evaluation["$defs"])
    guard = _dataset_schema("prospective_guard", ProspectiveGuard)
    schema["properties"]["prospective_guard"] = guard["properties"]["prospective_guard"]
    schema["$defs"].update(guard["$defs"])
    return schema


def _preview_result(operation: str, mode: ExecutionMode, **values: object) -> JsonDict:
    return {
        "schema_version": "chem.compute.ml.preview-operation.v1",
        "operation": operation,
        "execution_mode": mode.value,
        "status": "ok",
        "side_effects_executed": False,
        "side_effect_level": "P0",
        "training_executed": False,
        "runner_dispatch_permitted": False,
        "training_backend_available": False,
        "evaluation_executed": False,
        "qualification_ceiling": "fixture_validated_only",
        **values,
    }


def _scoped_preview_request(
    arguments: JsonDict,
    mode: ExecutionMode,
    *,
    evaluation: bool,
    artifact_read_root: Path | None = None,
) -> JsonDict:
    project = resolve_project_root(arguments["project_root"])
    raw = arguments["request"]
    if not isinstance(raw, dict):
        raise ValueError("ML preview request must be an object")
    payload = dict(raw)
    input_payload = payload.get("input_preview") if evaluation else payload
    if not isinstance(input_payload, dict):
        raise ValueError("ML input preview must be an object")
    if "decision_context" in input_payload:
        raise ValueError("embedded decision_context is not accepted by project preview tools")
    # New preparation requests inherit the route. Existing preview objects retain
    # their historical controlled default; missing mode never downgrades them.
    default = ExecutionMode.CONTROLLED.value if evaluation else mode.value
    if input_payload.get("execution_mode", default) != mode.value:
        raise ValueError("ML input execution_mode must match the active project route mode")
    if not evaluation:
        payload["execution_mode"] = mode.value
    snapshot = input_payload.get("dataset_snapshot")
    records = snapshot.get("source_hashes") if isinstance(snapshot, dict) else None
    if not isinstance(records, list) or not records:
        raise ValueError("dataset snapshot requires CSV source hashes")
    paths = set()
    for record in records:
        value = record.get("source_path") if isinstance(record, dict) else None
        if not isinstance(value, str) or not value:
            raise ValueError("dataset snapshot source_path must be a non-empty string")
        paths.add(value)
    # Request validators re-read CSV. Check raw JSON scope before constructing
    # either model, including the nested input preview in an evaluation request.
    _check_dataset_paths(project, paths)
    if evaluation and payload.get("prediction_evaluation") is not None:
        _check_prediction_evaluation_paths(
            project,
            payload["prediction_evaluation"]["request"],
            artifact_read_root=artifact_read_root,
        )
    return payload


def _check_prediction_evaluation_paths(
    project: Path, raw: JsonDict, *, artifact_read_root: Path | None = None
) -> None:
    if not isinstance(raw, dict):
        raise ValueError("prediction evaluation request must be an object")
    snapshot = raw.get("dataset_snapshot")
    records = snapshot.get("source_hashes") if isinstance(snapshot, dict) else None
    if not isinstance(records, list) or not records:
        raise ValueError("prediction evaluation dataset sources required")
    paths = set()
    for record in records:
        value = record.get("source_path") if isinstance(record, dict) else None
        if not isinstance(value, str) or not value:
            raise ValueError("prediction evaluation CSV source_path required")
        paths.add(value)
    _check_dataset_paths(project, paths)
    for name in ("prediction_artifact", "model_artifact"):
        artifact = raw.get(name)
        uri = artifact.get("uri") if isinstance(artifact, dict) else None
        if not isinstance(uri, str) or not uri:
            raise ValueError("prediction evaluation artifact uri required")
        _check_artifact_path(project, uri, artifact_read_root=artifact_read_root)


def _check_artifact_path(
    project: Path, reference: str, *, artifact_read_root: Path | None = None
) -> None:
    """Scope the exact path the domain reads, including original store file URIs.

    Core's resolver only inspects file metadata here. No artifact content or
    Pydantic domain validator is invoked before the project/symlink checks pass.
    Query/fragment and control characters cannot silently change URI identity.
    """
    from chem_compute_core.local_engine_files import local_reference_path

    try:
        if any(ord(char) < 32 or ord(char) == 127 for char in reference):
            raise ValueError("artifact reference contains control characters")
        if reference.startswith("file:"):
            parsed = urlparse(reference)
            if parsed.query or parsed.fragment or "?" in reference or "#" in reference:
                raise ValueError("artifact file URI cannot contain query or fragment")
        path = local_reference_path(reference)
        if any(ord(char) < 32 or ord(char) == 127 for char in str(path)):
            raise ValueError("artifact path contains control characters")
        if artifact_read_root is None or path.is_relative_to(project):
            _check_dataset_paths(project, {str(path)})
        else:
            path = worker_local_input(
                reference, project_root=project, artifact_read_root=artifact_read_root
            )
            if not path.is_file():
                raise ValueError("artifact must be a file")
    except (ValueError, OSError) as exc:
        raise AuthorizationTicketRootPolicyError("ml_dataset_source_path_invalid") from exc


def _read_sissopp_report(project: Path, report: SissoppReport) -> bytes:
    from chem_compute_ml.sissopp_regression import MAX_REPORT_BYTES

    path = Path(report.report_path)
    if path.suffix.lower() != ".dat" or path.name.upper().startswith("POTCAR"):
        raise ValueError("sissopp_requires_project_dat")
    _check_dataset_paths(project, {report.report_path})
    try:
        with path.open("rb") as stream:
            return stream.read(MAX_REPORT_BYTES + 1)
    except OSError as exc:
        raise ValueError("sissopp_report_unavailable") from exc


def _explanation_input(project: Path, raw: JsonDict) -> JsonDict:
    """Resolve only the original regression sources, using the same readers as fitting."""
    source = raw.get("regression")
    if not isinstance(source, dict):
        return raw
    if "receipt_path" in source:
        return reopen_explanation(project, raw)
    reference = raw.get("regression_receipt")
    if source.get("operation") == "grouped_regression_v1" and isinstance(source.get("rows"), dict):
        table = GroupedCsv.model_validate(source["rows"])
        expanded, audit = expand_csv(
            source, table, partial(read_table, project),
            prior_audit=reference.get("table_audit") if isinstance(reference, dict) else None,
        )
        key = "table_audit"
    elif source.get("operation") == "matrix_regression_v1":
        expanded, electronic = reopen_electronic(project, source)
        if electronic is None:
            return dict(raw, regression=expanded)
        key, audit = "reopened_electronic", electronic
    else:
        return raw
    if isinstance(reference, dict) and key in reference and reference[key] != audit:
        raise ValueError("explanation_regression_source_mismatch")
    return dict(raw, regression=expanded)


def ml_train_evaluate_predictions(arguments: JsonDict) -> JsonDict:
    mode = active_execution_mode() or configured_execution_mode()
    operation = "evaluate_predictions"
    if mode is ExecutionMode.CONTROLLED:
        return _preview_result(
            operation, mode, status="BLOCK", blockers=["ml_preview_requires_assist_or_reproducible"]
        )
    try:
        project = resolve_project_root(arguments["project_root"])
        scope = _artifact_read_scope(arguments)
        raw = arguments["request"]
        if "sissopp_inspection" in arguments and (
            not isinstance(raw, dict) or raw.get("operation") != "grouped_regression_v1"
        ):
            raise ValueError("sissopp_inspection_requires_grouped_regression")
        if "selection_structures" in arguments and (
            not isinstance(raw, dict) or raw.get("operation") not in ("predict_grouped_v1", "predict_multiobjective_v1")
        ):
            raise ValueError("selected_structures_require_prediction")
        if isinstance(raw, dict) and raw.get("operation") in (
            "grouped_regression_v1",
            "matrix_regression_v1",
            "predict_grouped_v1",
            "feature_explanation_v1",
            "grouped_parity_v1",
            "electronic_table_v1",
            "adsorption_panel_v1",
            "adsorption_table_v1",
            "vasp_trajectory_labels_v1",
            "screen_static_results_v1",
            "multiobjective_matrix_v1",
            "sparse_multiobjective_v1",
            "predict_multiobjective_v1",
        ):
            if scope is not None:
                raise ValueError("inline_regression_does_not_read_artifacts")
            try:
                operation = raw["operation"]
                electronic = None
                if operation in (
                    "matrix_regression_v1", "predict_grouped_v1", "multiobjective_matrix_v1", "predict_multiobjective_v1",
                    "sparse_multiobjective_v1",
                ):
                    raw, electronic = reopen_electronic(project, raw)
                if operation == "screen_static_results_v1":
                    report = screen_static_results(project, ScreenStaticResults.model_validate(raw))
                    return _preview_result(operation, mode, receipt=report, independent_validation=False)
                if operation == "vasp_trajectory_labels_v1":
                    return _preview_result(operation, mode, receipt=vasp_trajectory_labels(project, raw))
                if operation == "adsorption_panel_v1":
                    return _preview_result(operation, mode, receipt=adsorption_panel(project, raw))
                if operation == "adsorption_table_v1":
                    if "reviewed_samples" in raw:
                        handoff = reviewed_table_request(project, ReviewedAdsorptionTable.model_validate(raw))
                        return _preview_result(operation, mode, receipt=handoff)
                    return _preview_result(operation, mode, receipt=adsorption_table(project, raw))
                if operation == "electronic_table_v1":
                    return _preview_result(operation, mode, receipt=saved_table(project, raw))
                if operation == "grouped_parity_v1":
                    return _preview_result(
                        operation, mode, receipt=parity_report(project, raw),
                        **({"prediction_executed": True} if raw.get("expected_formula_sha256") else {}),
                        evaluation_executed=True, independent_validation=False,
                        metric_origin=raw["scope"], training_executed=raw.get("linear_feature") is not None,
                        training_backend_available=raw.get("linear_feature") is not None,
                    )
                if operation == "feature_explanation_v1":
                    receipt, refitted = explain_grouped_regression_run(_explanation_input(project, raw))
                    return _preview_result(
                        operation, mode, receipt=receipt, training_executed=refitted, training_backend_available=True,
                        evaluation_executed=True, independent_validation=False,
                        metric_origin=raw["scope"],
                    )
                if operation in ("predict_grouped_v1", "predict_multiobjective_v1"):
                    grouped = operation == "predict_grouped_v1"
                    predictor: Callable[[JsonDict], JsonDict] = predict if grouped else predict_multiobjective
                    restored = None
                    if grouped and isinstance(raw.get("artifact"), dict) and "receipt_path" in raw["artifact"]:
                        raw, restored = reopen_regression(project, raw)
                        if "candidate_table" in restored:
                            table = restored["candidate_table"]
                            predictor = partial(
                                predict, candidate_csv_sha256=table.get("joined_input_sha256", table["file_sha256"]),
                                csv_records={r["sample_id"]: r for r in table["records"]},
                                csv_export=table.get("export_format") == "csv",
                            )
                    elif not grouped and isinstance(raw.get("bundle"), dict) and "receipt_path" in raw["bundle"]:
                        raw, restored = reopen_joint(project, raw)
                    elif grouped and isinstance(raw.get("candidates"), dict):
                        raise ValueError("candidate_csv_requires_saved_regression")
                    acquisition = raw.get("acquisition") if grouped else None
                    rows = acquisition.get("rows") if isinstance(acquisition, dict) else None
                    if isinstance(rows, dict) and "receipt_path" in rows:
                        raw, original_pool = reopen_prices(project, raw)
                        receipt = predictor(raw)
                        if receipt["acquisition"]["pool_sha256"] != original_pool:
                            raise ValueError("saved_prices_pool_mismatch")
                        receipt = continued_selection(receipt, rows)
                    elif rows == "review_csv" or isinstance(rows, dict):
                        receipt = review_selection(project, raw, predictor)
                    else:
                        receipt = predictor(raw)
                    if electronic is not None:
                        receipt = dict(receipt, reopened_electronic=electronic)
                    if restored is not None:
                        if table_audit := restored.pop("candidate_table", None):
                            receipt = candidate_view(receipt, table_audit, raw.get("page_offset", 0))
                        receipt = dict(receipt, reopened_training=restored)
                    if "selection_structures" in arguments:
                        options = SelectionStructures.model_validate(arguments["selection_structures"])
                        if options.samples == "mixed_csv":
                            plan = receipt.get("candidate_table", {}).get("follow_up")
                            if not plan:
                                raise ValueError("mixed_csv_requires_nonempty_follow_up")
                        else:
                            plan = receipt.get("acquisition" if grouped else "plan")
                            if not plan:
                                raise ValueError("selected_structures_require_acquisition")
                        binding = selected_structures(project, raw, plan, options)
                        receipt = dict(receipt, selection_structures=binding)
                        if options.emt_feedback is not None:
                            from servers.ml_emt_feedback import emt_feedback

                            if (options.samples != "mixed_csv" or options.task_family != "static"
                                    or not all(options.periodic_boundary_flags) or options.incar_overrides):
                                raise ValueError("emt_feedback_requires_periodic_static_mixed_csv_without_overrides")
                            receipt["emt_feedback"] = emt_feedback(
                                project, arguments["request"], raw["artifact"], binding, options.emt_feedback,
                            )
                    return _preview_result(
                        operation, mode, receipt=receipt,
                        prediction_executed=receipt.get("cache_status") not in ("hit", "coalesced"),
                        independent_validation=False,
                    )
                if operation == "grouped_regression_v1" and "emt_feedback" in raw:
                    from servers.ml_emt_feedback import refit_emt

                    if "sissopp_inspection" in arguments:
                        raise ValueError("emt_refit_does_not_support_sissopp")
                    receipt = refit_emt(project, EmtRefit.model_validate(raw))
                    return _preview_result(
                        operation, mode, receipt=receipt, training_executed=True, training_backend_available=True,
                        evaluation_executed=True, prediction_executed=bool(receipt["candidates"]),
                        metric_origin="grouped_out_of_fold", independent_validation=False,
                    )
                if operation == "sparse_multiobjective_v1":
                    if "metal_split_csv" in raw:
                        if set(raw) != {"operation", "metal_split_csv"}:
                            raise ValueError("metal_split_audit_separate_from_fit")
                        table_ref = CsvReference.model_validate(raw["metal_split_csv"])
                        audit = metal_split_audit(table_ref, read_table(project, table_ref))
                        return _preview_result(operation, mode, receipt=audit, independent_validation=False)
                    parent = previous_sparse_panel(project, raw["previous_panel"]) if "previous_panel" in raw else None
                    # Reopening a reviewed panel must not silently drop its identity
                    # checks. Missing receipts veto new cells only, in review and refit.
                    if (parent and "contrast_csv" in raw and raw.get("contrast_endpoints") is None
                            and "endpoint_review" in (parent.get("table_audit") or {})):
                        raw = dict(raw, contrast_endpoints=[])
                    if "review_only" in raw:
                        allowed = {"operation", "previous_panel", "review_only", "contrast_review_budget"}
                        allowed.add("contrast_endpoints")
                        allowed.update({"compare_to", "contrast_material_id", "source_table", "contrast_completion_budget", "contrast_csv"})
                        if raw["review_only"] is not True or not parent or set(raw) - allowed:
                            raise ValueError("sparse_review_requires_only_previous_panel")
                        balance = (AcquisitionBalance.model_validate(raw["contrast_review_budget"])
                                   if "contrast_review_budget" in raw else None)
                        material = raw.get("contrast_material_id")
                        completion_budget = (ContrastCompletionBudget.model_validate(raw["contrast_completion_budget"])
                                             if "contrast_completion_budget" in raw else None)
                        baseline = previous_sparse_panel(project, raw["compare_to"]) if "compare_to" in raw else None
                        if sum(x is not None for x in (material, balance, completion_budget or baseline)) > 1:
                            raise ValueError("contrast_trace_separate_from_budget_review")
                        content = None
                        if "source_table" in raw:
                            table_ref = CsvReference.model_validate(raw["source_table"])
                            if not material and completion_budget is None:
                                raise ValueError("contrast_trace_requires_material_and_original_table")
                            content = (table_ref, read_table(project, table_ref))
                        returns = None
                        if "contrast_csv" in raw:
                            returned = ContrastCsv.model_validate(raw["contrast_csv"])
                            returns = (returned, read_table(project, returned))
                        endpoints = None
                        if "contrast_endpoints" in raw:
                            if not returns:
                                raise ValueError("contrast_endpoints_require_csv_return_review")
                            endpoints = contrast_endpoints(project, raw["contrast_endpoints"])
                        review = review_sparse_panel(parent, balance, material=material, source=content, returns=returns,
                                                     endpoints=endpoints,
                                                     completion_budget=completion_budget, compare_to=baseline)
                        return _preview_result(operation, mode, receipt=review, independent_validation=False)
                    if "completion_extxyz" in raw:
                        audit = review_completion_sources(project, raw, parent)
                        return _preview_result(operation, mode, receipt=audit, independent_validation=False)
                    if "completion_preview" in raw:
                        return _preview_result(operation, mode, receipt=sparse_preview(project, raw, parent))
                    table_audit = adsorption_audit = None
                    if "adsorption_csv" in raw:
                        raw, adsorption_audit = expand_adsorption_csv(
                            SparseAdsorptionTable.model_validate({k: v for k, v in raw.items() if k != "previous_panel"}),
                            partial(read_table, project),
                        )
                        if parent is not None:
                            delta = adsorption_csv_delta(raw, parent, adsorption_audit)
                            additions = delta.pop("request")
                            if additions is None:
                                return _preview_result(
                                    operation, mode, receipt=dict(completion_return=delta, adsorption_audit=adsorption_audit),
                                    independent_validation=False,
                                )
                            raw = additions
                            adsorption_audit["completion_return"] = delta
                    elif "contrast_csv" in raw:
                        links = raw.get("contrast_endpoints")
                        paired = ContrastTable.model_validate({
                            k: v for k, v in raw.items() if k not in {"previous_panel", "contrast_endpoints"}
                        })
                        raw, table_audit = expand_contrast_csv(paired, read_table(project, paired.contrast_csv), parent)
                        if links is not None:
                            if not parent:
                                raise ValueError("contrast_endpoints_require_previous_panel")
                            gate = contrast_endpoint_review(parent, table_audit, contrast_endpoints(project, links))
                            if not gate["all_eligible"]:
                                return _preview_result(
                                    operation, mode, status="blocked", code="contrast_endpoint_review_required",
                                    endpoint_review=gate, independent_validation=False,
                                )
                            table_audit["endpoint_review"] = gate
                        parent = None  # CSV delta already checked; not a completion budget replay.
                    sparse_receipt = fit_sparse_multiobjective(
                        {k: v for k, v in raw.items() if k != "previous_panel"}, previous=parent,
                        paired_csv=table_audit is not None,
                    )
                    if electronic is not None or table_audit is not None or adsorption_audit is not None:
                        sparse_receipt.pop("receipt_sha256")
                        if table_audit is not None:
                            sparse_receipt["table_audit"] = table_audit
                        elif adsorption_audit is not None:
                            if plan := sparse_receipt.get("completion"):
                                records = {r["sample_id"]: r["csv_record_number"]
                                           for r in adsorption_audit["missing_targets"] if r["split"] == "train"}
                                plan["adsorption_sources"] = dict(
                                    **adsorption_audit.pop("completion_basis"),
                                    selected_records={s["sample_id"]: records[s["sample_id"]] for s in plan["selected"]},
                                )
                            sparse_receipt["adsorption_audit"] = adsorption_audit
                        else:
                            sparse_receipt["reopened_electronic"] = electronic
                        sparse_receipt["receipt_sha256"] = digest(sparse_receipt)
                    fitted = bool(sparse_receipt["fitted_layers"])
                    forecasts = sparse_receipt.get("energy_contrast", {}).get("unlabelled_predictions", {})
                    return _preview_result(
                        operation, mode, receipt=sparse_receipt, training_executed=fitted,
                        evaluation_executed=fitted,
                        **({"prediction_executed": any("prediction" in r for r in forecasts.values())} if forecasts else {}),
                        training_backend_available=fitted or find_spec("sklearn") is not None,
                        metric_origin="shared_group_holdout" if fitted else "not_evaluable",
                        independent_validation=False,
                    )
                if operation == "multiobjective_matrix_v1":
                    receipt = fit_multiobjective(raw)
                    if electronic is not None:
                        receipt = dict(receipt, reopened_electronic=electronic)
                elif operation == "matrix_regression_v1":
                    raw, response_audit = expand_responses(project, raw)
                    status_source = None
                    if "status_model" in raw:
                        raw = raw.copy()
                        status_source = SavedRegression.model_validate(raw.pop("status_model"))
                        if not isinstance(raw.get("feedback"), dict) or raw["feedback"].get("new_batches") != 0:
                            raise ValueError("status_model_requires_zero_new_batches")
                    # Keep the same checks on all label and status transitions, even without a fit.
                    batch, matrix = convert(raw)
                    if status_source:
                        receipt = reopen_status_model(project, status_source, raw["feedback"]["plan"], matrix)
                    else:
                        receipt = dict(
                            grouped_regression(batch, matrix_spec=matrix["spec"]), matrix=matrix
                        )
                    if electronic is not None:
                        receipt = dict(receipt, reopened_electronic=electronic)
                    if response_audit:
                        receipt["response_sheets"] = response_audit
                    if (raw.get("feedback") or {}).get("next_round") is not None:
                        receipt["next_round"] = next_round(
                            AcquisitionFeedback.model_validate(raw["feedback"]), receipt.get("artifact_sha256"),
                            [receipt["dataset_version"]["training_and_calibration_latest"]],
                            {batch["target"]["name"]: set(matrix["trainable_samples"])},
                        )
                    if status_source:
                        return _preview_result(
                            operation, mode, receipt=receipt, prediction_executed=False,
                            independent_validation=False, metric_origin="not_evaluated",
                        )
                else:
                    audit = None
                    if isinstance(raw.get("rows"), dict):
                        table = GroupedCsv.model_validate(raw["rows"])
                        raw, audit = expand_csv(raw, table, partial(read_table, project))
                    inspection = (
                        SissoppInspection.model_validate(arguments["sissopp_inspection"])
                        if "sissopp_inspection" in arguments else None
                    )
                    report = inspection.report if inspection is not None else None
                    receipt = grouped_regression(
                        raw, sissopp_inspection=inspection,
                        report_bytes=_read_sissopp_report(project, report) if report else None,
                    )
                    if audit is not None:
                        receipt = dict(receipt, table_audit=audit)
                    if inspection is not None:
                        return _preview_result(
                            operation, mode, receipt=receipt, independent_validation=False,
                            evaluation_executed=report is not None,
                            metric_origin="external_formula_replay" if report else "not_evaluated",
                        )
            except TuningInterrupted as exc:
                target = {"target": exc.target} if isinstance(exc, MultiobjectiveTuningInterrupted) else {}
                return _preview_result(
                    operation, mode, status="partial",
                    blockers=[str(exc).split(":", 1)[0]], message=str(exc),
                    receipt=dict(
                        tuning_checkpoint=exc.checkpoint, tuning_checkpoint_sha256=exc.sha256,
                        tuning_work=exc.work,
                        **target,
                    ),
                )
            except ImportError as exc:
                return _preview_result(
                    operation,
                    mode,
                    status="BLOCK",
                    blockers=["regression_dependency_missing"],
                    message=str(exc),
                )
            return _preview_result(
                operation,
                mode,
                receipt=receipt,
                training_executed=True,
                training_backend_available=True,
                evaluation_executed=True,
                metric_origin="grouped_out_of_fold",
                independent_validation=False,
            )
        _check_prediction_evaluation_paths(project, raw, artifact_read_root=scope)
        evaluation = evaluate_ml_prediction_artifact(
            MlPredictionEvaluationRequest.model_validate_json(json.dumps(raw, allow_nan=False))
        )
        return _preview_result(
            operation,
            mode,
            receipt=evaluation.model_dump(mode="json"),
            metric_origin=evaluation.metric_origin,
            model_execution_verified=False,
            dataset_revalidated=True,
            **_artifact_scope_result(scope),
            **(
                {
                    "interval_calibration_evidence": build_ml_interval_calibration_evidence(
                        evaluation
                    ).model_dump(mode="json")
                }
                if evaluation.interval_coverage is not None
                else {}
            ),
        )
    except AuthorizationTicketRootPolicyError as exc:
        return _preview_result(operation, mode, status="BLOCK", blockers=[exc.code])
    except (KeyError, ValueError, TypeError, OverflowError) as exc:
        return _preview_result(
            operation,
            mode,
            status="BLOCK",
            blockers=["ml_prediction_evaluation_failed"],
            message=str(exc)[:500],
        )
    except OSError as exc:
        return _preview_result(
            operation,
            mode,
            status="BLOCK",
            blockers=["ml_preview_source_read_failed"],
            exception_type=type(exc).__name__,
        )


def _check_candidate_prediction_paths(
    project: Path, raw: JsonDict, *, artifact_read_root: Path | None = None
) -> None:
    if not isinstance(raw, dict):
        raise ValueError("candidate prediction request must be an object")
    for name in ("pool_artifact", "prediction_artifact"):
        artifact = raw.get(name)
        uri = artifact.get("uri") if isinstance(artifact, dict) else None
        if not isinstance(uri, str) or not uri:
            raise ValueError("candidate prediction artifact uri required")
        _check_artifact_path(
            project, uri, artifact_read_root=artifact_read_root if name != "pool_artifact" else None
        )
    evaluation = raw.get("evaluation_receipt")
    if not isinstance(evaluation, dict):
        raise ValueError("candidate prediction evaluation receipt required")
    _check_prediction_evaluation_paths(
        project, evaluation["request"], artifact_read_root=artifact_read_root
    )


def ml_train_import_candidate_predictions(arguments: JsonDict) -> JsonDict:
    mode = active_execution_mode() or configured_execution_mode()
    operation = "import_candidate_predictions"
    if mode is ExecutionMode.CONTROLLED:
        return _preview_result(
            operation, mode, status="BLOCK", blockers=["ml_preview_requires_assist_or_reproducible"]
        )
    try:
        project = resolve_project_root(arguments["project_root"])
        scope = _artifact_read_scope(arguments)
        raw = arguments["request"]
        _check_candidate_prediction_paths(project, raw, artifact_read_root=scope)
        receipt = import_ml_candidate_predictions(
            MlCandidatePredictionRequest.model_validate_json(json.dumps(raw, allow_nan=False))
        )
        return _preview_result(
            operation,
            mode,
            receipt=receipt.model_dump(mode="json"),
            benchmark_payload=receipt.benchmark_payload,
            prediction_origin="imported_prediction_file",
            model_execution_verified=False,
            uncertainty_calibrated=False,
            candidate_inputs_revalidated=True,
            dataset_revalidated=True,
            **_artifact_scope_result(scope),
        )
    except AuthorizationTicketRootPolicyError as exc:
        return _preview_result(operation, mode, status="BLOCK", blockers=[exc.code])
    except (KeyError, ValueError, TypeError, OverflowError) as exc:
        return _preview_result(
            operation,
            mode,
            status="BLOCK",
            blockers=["ml_candidate_prediction_import_failed"],
            message=str(exc)[:500],
        )
    except OSError as exc:
        return _preview_result(
            operation,
            mode,
            status="BLOCK",
            blockers=["ml_preview_source_read_failed"],
            exception_type=type(exc).__name__,
        )


def ml_train_prepare_inputs(arguments: JsonDict) -> JsonDict:
    return _preview_operation(arguments, evaluation=False)


def ml_train_evaluation_preview(arguments: JsonDict) -> JsonDict:
    return _preview_operation(arguments, evaluation=True)


def ml_train_rank_candidates(arguments: JsonDict) -> JsonDict:
    return _ranking_operation(arguments, restore=False)


def ml_train_validate_ranking(arguments: JsonDict) -> JsonDict:
    return _ranking_operation(arguments, restore=True)


def _ranking_operation(arguments: JsonDict, *, restore: bool) -> JsonDict:
    mode = active_execution_mode() or configured_execution_mode()
    operation = "validate_ranking" if restore else "rank_candidates"
    scope = None

    def result(**values: object) -> JsonDict:
        details = {
            "schema_version": "chem.compute.ml.ranking-operation.v1",
            "prediction_origin": "caller_supplied_preview",
            "metric_origin": "caller_supplied_preview",
            "dataset_revalidated": False,
            **_artifact_scope_result(scope),
            **values,
        }
        return _preview_result(
            operation,
            mode,
            **details,
        )

    if mode is ExecutionMode.CONTROLLED:
        return result(status="BLOCK", blockers=["ml_preview_requires_assist_or_reproducible"])
    try:
        scope = _artifact_read_scope(arguments)
        if restore:
            project = resolve_project_root(arguments["project_root"])
            raw = arguments["snapshot"]
            if durable_state_payload_sha256(raw) != arguments["snapshot_sha256"]:
                raise ValueError("ranking snapshot hash mismatch")
            training_payload = raw["request"]["training_preview"]
            if not isinstance(training_payload, dict):
                raise ValueError("ranking training preview must be an object")
            evaluation = training_payload.get("prediction_evaluation")
            if evaluation is not None:
                _check_prediction_evaluation_paths(
                    project, evaluation["request"], artifact_read_root=scope
                )
            candidates = raw["request"].get("candidate_predictions")
            if candidates is not None:
                _check_candidate_prediction_paths(
                    project, candidates["request"], artifact_read_root=scope
                )
            snapshot = MlRankingSnapshot.model_validate_json(json.dumps(raw, allow_nan=False))
        else:
            payload = _scoped_preview_request(
                {
                    "project_root": arguments["project_root"],
                    "request": arguments["evaluation_request"],
                },
                mode,
                evaluation=True,
                artifact_read_root=scope,
            )
            ranking = arguments["request"]
            if not isinstance(ranking, dict) or "training_preview" in ranking:
                raise ValueError("ranking request must omit caller-supplied training_preview")
            if ranking.get("candidate_predictions") is not None:
                project = resolve_project_root(arguments["project_root"])
                _check_candidate_prediction_paths(
                    project, ranking["candidate_predictions"]["request"], artifact_read_root=scope
                )
            training = compile_ml_training_evaluation_preview(
                MlTrainingEvaluationPreviewRequest.model_validate_json(
                    json.dumps(payload, allow_nan=False)
                )
            )
            benchmark = ranking.get("benchmark_payload")
            metrics = benchmark.get("metrics") if isinstance(benchmark, dict) else None
            if (
                not isinstance(metrics, dict)
                or any(isinstance(value, bool) for value in metrics.values())
                or metrics != training.metric_results
            ):
                raise ValueError("ranking benchmark metrics must match the evaluation preview")
            request = MlActiveLearningBridgeRequest.model_validate_json(
                json.dumps(
                    {**ranking, "training_preview": training.model_dump(mode="json")},
                    allow_nan=False,
                )
            )
            if "prospective_guard" in arguments:
                request, _ = protect_prospective_round(
                    resolve_project_root(arguments["project_root"]), arguments["prospective_guard"], request,
                )
            snapshot = build_ml_ranking_snapshot(request)
        if snapshot.request.training_preview.execution_mode is not mode:
            raise ValueError(
                "ranking snapshot execution_mode must match the active project route mode"
            )
        exported = snapshot.model_dump(mode="json")
        selection = {}
        if restore and "selection_structures" in arguments and not snapshot.bridge.blockers:
            options = RankingSelection.model_validate(arguments["selection_structures"])
            selection["selection_structures"] = ranked_structures(project, snapshot, arguments["snapshot_sha256"], options)
            if options.static_results:
                selection["static_observations"] = ranked_static_observations(
                    project, snapshot, selection["selection_structures"], options,
                )
        return result(
            **selection,
            status="BLOCK" if snapshot.bridge.blockers else "ok",
            blockers=list(snapshot.bridge.blockers),
            snapshot=exported,
            snapshot_sha256=durable_state_payload_sha256(exported),
            prediction_origin=(
                "imported_prediction_file"
                if snapshot.request.candidate_predictions
                else "caller_supplied_preview"
            ),
            **(
                {
                    "candidate_inputs_revalidated": True,
                    "uncertainty_calibrated": False,
                    "model_execution_verified": False,
                }
                if snapshot.request.candidate_predictions
                else {}
            ),
            metric_origin=(
                "recomputed_supplied_predictions"
                if snapshot.request.training_preview.prediction_evaluation
                else "caller_supplied_preview"
            ),
            dataset_revalidated=(
                not restore or snapshot.request.training_preview.prediction_evaluation is not None
            ),
        )
    except AuthorizationTicketRootPolicyError as exc:
        return result(status="BLOCK", blockers=[exc.code])
    except ValidationError as exc:
        return result(
            status="BLOCK",
            blockers=["ml_ranking_validation_failed"],
            validation_errors=exc.errors(
                include_input=False, include_context=False, include_url=False
            ),
        )
    except (KeyError, ValueError, TypeError, OverflowError) as exc:
        return result(
            status="BLOCK", blockers=["ml_ranking_validation_failed"], message=str(exc)[:500]
        )
    except OSError as exc:
        return result(
            status="BLOCK",
            blockers=["ml_preview_source_read_failed"],
            exception_type=type(exc).__name__,
        )


def _preview_operation(arguments: JsonDict, *, evaluation: bool) -> JsonDict:
    mode = active_execution_mode() or configured_execution_mode()
    operation = "evaluation_preview" if evaluation else "prepare_inputs"
    if mode is ExecutionMode.CONTROLLED:
        return _preview_result(
            operation, mode, status="BLOCK", blockers=["ml_preview_requires_assist_or_reproducible"]
        )
    try:
        scope = _artifact_read_scope(arguments) if evaluation else None
        payload = _scoped_preview_request(
            arguments, mode, evaluation=evaluation, artifact_read_root=scope
        )
        encoded = json.dumps(payload, allow_nan=False)
        if evaluation:
            preview = compile_ml_training_evaluation_preview(
                MlTrainingEvaluationPreviewRequest.model_validate_json(encoded)
            )
        else:
            preview = prepare_ml_input_object_preview(
                MlInputObjectPreviewRequest.model_validate_json(encoded)
            )
        result = preview.model_dump(mode="json")
        return _preview_result(
            operation,
            mode,
            status="BLOCK" if preview.blockers else "ok",
            blockers=list(preview.blockers),
            preview=result,
            preview_sha256=durable_state_payload_sha256(result),
            **_artifact_scope_result(scope),
            **(
                {
                    "metric_origin": (
                        "recomputed_supplied_predictions"
                        if preview.prediction_evaluation
                        else "caller_supplied_preview"
                    )
                }
                if evaluation
                else {}
            ),
        )
    except AuthorizationTicketRootPolicyError as exc:
        return _preview_result(operation, mode, status="BLOCK", blockers=[exc.code])
    except ValidationError as exc:
        return _preview_result(
            operation,
            mode,
            status="BLOCK",
            blockers=["ml_preview_validation_failed"],
            validation_errors=exc.errors(
                include_input=False, include_context=False, include_url=False
            ),
        )
    except (KeyError, ValueError, TypeError) as exc:
        return _preview_result(
            operation,
            mode,
            status="BLOCK",
            blockers=["ml_preview_validation_failed"],
            message=str(exc)[:500],
        )
    except OSError as exc:
        return _preview_result(
            operation,
            mode,
            status="BLOCK",
            blockers=["ml_preview_source_read_failed"],
            exception_type=type(exc).__name__,
        )


def ml_train_profile(_arguments: JsonDict) -> JsonDict:
    return {
        "status": "ok",
        "training_backend_available": False,
        "runner_dispatch_permitted": False,
        "python": MAIN_PYTHON,
        "libraries": {"mlflow": "main-python", "dvc": "main-python", "torch": "main-python"},
    }


def ml_train_mlp(arguments: JsonDict) -> JsonDict:
    try:
        project = resolve_project_root(arguments["project_root"])
    except (KeyError, ValueError, OSError, AuthorizationTicketRootPolicyError):
        return {"status": "blocked", "code": "mlp_project_scope_invalid"}
    return run_mlp_workflow(arguments, project=project)


def mlp_read_receipt(arguments: JsonDict) -> JsonDict:
    try:
        project = resolve_project_root(arguments["project_root"])
    except (KeyError, ValueError, OSError, AuthorizationTicketRootPolicyError):
        return {"status": "blocked", "code": "mlp_project_scope_invalid"}
    return inspect_mlp_workflow(arguments, project=project)


def ml_train_mlflow_version(arguments: JsonDict) -> JsonDict:
    code = """
import json
import mlflow
print(json.dumps({"mlflow": getattr(mlflow, "__version__", "unknown")}))
"""
    return run_process(
        command=[MAIN_PYTHON, "-c", code],
        workdir=tempfile.gettempdir(),
        timeout_seconds=int(arguments.get("timeout_seconds") or 60),
        tool_id="mlflow",
        env_id="main-python",
        side_effect_level="P1_local_process",
        qualification_boundary="MLflow import/version probe only",
    )


def ml_train_create_run_manifest(arguments: JsonDict) -> JsonDict:
    output_path = Path(str(arguments["output_path"])).absolute()
    manifest = {
        "status": "planned",
        "run_name": str(arguments["run_name"]),
        "dataset_ref": arguments.get("dataset_ref"),
        "model_name": arguments.get("model_name"),
        "parameters": arguments.get("parameters") or {},
        "created_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_new_text(
        output_path, json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {
        "status": "ok",
        "manifest_path": str(output_path),
        "manifest": manifest,
        "training_executed": False,
        "runner_dispatch_permitted": False,
        "training_backend_available": False,
    }


def ml_train_inspect_metrics(arguments: JsonDict) -> JsonDict:
    path = Path(str(arguments["path"])).resolve()
    required = arguments.get("required_metrics") or []

    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate_metric_key")
        return obj

    blockers = []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
        metrics = payload.get("metrics", payload) if isinstance(payload, dict) else None
        if not isinstance(metrics, dict) or not metrics:
            blockers.append("nonempty_metrics_object_required")
            metrics = {}
    except OSError:
        blockers.append("metrics_file_unreadable")
        metrics = {}
    except (ValueError, RecursionError) as exc:
        blockers.append("duplicate_metric_key" if str(exc) == "duplicate_metric_key" else "invalid_metrics_json")
        metrics = {}
    missing = [name for name in required if name not in metrics]
    non_numeric = [
        name for name, value in metrics.items()
        if type(value) not in (int, float) or (isinstance(value, float) and not math.isfinite(value))
    ]
    if missing:
        blockers.append("required_metrics_missing")
    if non_numeric:
        blockers.append("finite_numeric_metrics_required")
        for name in non_numeric:
            metrics[name] = None
    return {
        "status": "invalid" if blockers else "ok",
        "blockers": blockers,
        "path": str(path),
        "metric_count": len(metrics),
        "missing": missing,
        "non_numeric": non_numeric,
        "metrics": metrics,
    }


def ml_train_checkpoint_summary(arguments: JsonDict) -> JsonDict:
    checkpoint_dir = Path(str(arguments["checkpoint_dir"])).resolve()
    pattern = str(arguments.get("glob") or "*")
    files = [
        {"path": str(path), "name": path.name, "size": path.stat().st_size}
        for path in sorted(checkpoint_dir.glob(pattern))
        if path.is_file()
    ]
    return {
        "status": "ok",
        "checkpoint_dir": str(checkpoint_dir),
        "file_count": len(files),
        "files": files,
    }
