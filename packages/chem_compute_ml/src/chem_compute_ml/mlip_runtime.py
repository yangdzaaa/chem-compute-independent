from __future__ import annotations

import contextlib
import hashlib
import json
import os
import posixpath
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from chem_compute_core.execution_mode import ExecutionMode, active_execution_mode
from chem_compute_core.project_runtime_ports import (
    record_project_execution,
    run_remote_process,
    validate_authorization_ticket_scope,
    validate_project_lease_scope,
)
from chem_compute_core.runtime_support import (
    REMOTE_DEFAULT_TARGET,
    REMOTE_PROFILE_ID,
    JsonDict,
    ToolSpec,
    declared_ssh_hosts,
    normalize_remote_target,
    object_schema,
    optional_string,
    quote_linux,
    quote_linux_args,
)

from chem_compute_ml.json_records import parse_json_record
from chem_compute_ml.mlip_comparison import (
    _tie_aware_ranks as _tie_aware_ranks,
)
from chem_compute_ml.mlip_comparison import (
    mlip_compare_model_agreement as mlip_compare_model_agreement,
)
from chem_compute_ml.mlip_model_selection import (
    EVIDENCE_BOUNDARY as EVIDENCE_BOUNDARY,
)
from chem_compute_ml.mlip_model_selection import (
    MODEL_DEFAULTS as MODEL_DEFAULTS,
)
from chem_compute_ml.mlip_model_selection import (
    REMOTE_RUNTIME_ROOT as REMOTE_RUNTIME_ROOT,
)
from chem_compute_ml.mlip_model_selection import (
    WEIGHTS as WEIGHTS,
)
from chem_compute_ml.mlip_model_selection import (
    _normalize_model as _normalize_model,
)
from chem_compute_ml.mlip_model_selection import (
    _select_model_from_task as _select_model_from_task,
)
from chem_compute_ml.mlip_model_selection import (
    _select_weight as _select_weight,
)
from chem_compute_ml.mlip_model_selection import (
    _selection_payload as _selection_payload,
)
from chem_compute_ml.mlip_model_selection import (
    mlip_select_model_weight as mlip_select_model_weight,
)

REMOTE_PROJECT_ROOT = os.environ.get("CHEM_REMOTE_PROJECT_ROOT", "").strip()
REMOTE_MLIP_ROOT = os.environ.get(
    "CHEM_MLIP_REMOTE_ROOT", f"{REMOTE_RUNTIME_ROOT}/runs" if REMOTE_RUNTIME_ROOT else ""
).strip()
MODEL_PYTHONS = {
    "chgnet": f"{REMOTE_RUNTIME_ROOT}/envs/chgnet-0.4.2/bin/python",
    "sevennet": f"{REMOTE_RUNTIME_ROOT}/envs/sevennet-0.12.1/bin/python",
    "mattersim": f"{REMOTE_RUNTIME_ROOT}/envs/mattersim-1.2.3/bin/python",
    "mace": os.environ.get("CHEM_MLIP_MACE_PYTHON", f"{REMOTE_RUNTIME_ROOT}/envs/mace/bin/python"),
    "matgl": os.environ.get(
        "CHEM_MLIP_MATGL_PYTHON", f"{REMOTE_RUNTIME_ROOT}/envs/matgl/bin/python"
    ),
}


def _calibration_schema():
    from chem_compute_ml.split_calibration import Calibration

    schema = Calibration.model_json_schema()
    schema["properties"]["rows"]["items"] = schema.pop("$defs")["DeltaRow"]
    schema["description"] = "Within-method energy changes for matching endpoints in eV. Supply one weight/head per model_ref, common settings_hash, domain_ref and global material, parent and rotation group IDs. Historical rows are descriptive only."
    return schema


def tools() -> list[ToolSpec]:
    from chem_compute_ml.mlip_availability import FAMILY_SPECS

    specifications = [
        ToolSpec(
            name="mlip_runtime_profile",
            description=(
                "Report the configured MLIP runtime profile, model registry, and optional live probe. "
                "Set availability_only=true for a read-only local receipt covering registered worker "
                "families plus DeepMD and NEP. Checks package metadata and files without model loading."
            ),
            input_schema=object_schema(
                {
                    "target": {"type": "string"},
                    "model": {"type": "string"},
                    "weight_ref": {"type": "string"},
                    "live_probe": {"type": "boolean"},
                    "load_models": {"type": "boolean"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 600},
                    "dry_run": {"type": "boolean"},
                    "parameters": {"type": "object"},
                    "resources": {"type": "object"},
                    "task_id": {"type": "string"},
                    "authorization_ticket": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                    "project_lease_path": {"type": "string"},
                    "project_operation": {"type": "string"},
                    "lease_id": {"type": "string"},
                    "project_root": {"type": "string"},
                    "availability_only": {"type": "boolean"},
                    "families": {
                        "type": "array", "minItems": 1, "uniqueItems": True,
                        "items": {
                            "type": "string",
                            "enum": list(FAMILY_SPECS),
                        },
                    },
                    "verify_weights": {"type": "boolean"},
                }
            ),
            handler=mlip_runtime_profile,
        ),
        ToolSpec(
            name="mlip_select_model_weight",
            description=(
                "Select an MLIP model and exact weight. execution_site=local uses the installed catalog "
                "and composition/state/reference routing; remote keeps the configured cluster registry. "
                "For local selection supply system_kind and optional elements. Inspect state_capabilities "
                "separately from element_coverage. Unsupported state requests are blocked. "
                "Explicit model and weight_ref override automatic task selection."
            ),
            input_schema=object_schema(
                {
                    "task": {"type": "string"},
                    "elements": {
                        "type": "array", "minItems": 1, "items": {"type": "string"},
                        "description": "Local composition symbols for catalog screening. Supply system_kind.",
                    },
                    "special_electronic_state": {
                        "type": "string", "minLength": 1,
                        "description": "Required special state, e.g. an excited state. No current adapter can enforce it.",
                    },
                    "model": {"type": "string"},
                    "weight_ref": {"type": "string"},
                    "preference": {
                        "type": "string",
                        "enum": ["best", "fast", "compatibility", "cross_model"],
                    },
                }
            ),
            handler=mlip_select_model_weight,
        ),
        ToolSpec(
            name="mlip_score_structure",
            description="Run CPU MLIP scoring on the configured target or execution_site=local. Local all_frames ranks conformers with one load per model. Use local weight_refs for sequential same-geometry force comparison and within-weight rankings. Preview unless dry_run=false locally.",
            input_schema=object_schema(
                {
                    "structure": {"type": "string"},
                    "target": {"type": "string"},
                    "model": {"type": "string"},
                    "weight_ref": {"type": "string"},
                    "weight_refs": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                        "minItems": 2,
                        "uniqueItems": True,
                        "description": "Local only. Exact installed weights in execution order, mutually exclusive with model and weight_ref. timeout_seconds and threads apply per model. Use checkpoint=true for resumable scoring.",
                    },
                    "force_floor_eV_A": {
                        "type": "number",
                        "minimum": 0,
                        "description": "With weight_refs, exclude force magnitudes at or below this value from directional comparison. Default excludes only exact zeros.",
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 128,
                        "description": "With weight_refs, retain each weight's top k including boundary ties. "
                        "An explicit k cannot exceed the selected frame count. Default up to 5.",
                    },
                    "tie_tolerance_ev": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 1,
                        "description": "With weight_refs, within-weight energy tie tolerance in eV (default 1e-6).",
                    },
                    "task": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 1200},
                    "dry_run": {"type": "boolean"},
                    "authorization_ticket": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                    "project_lease_path": {"type": "string"},
                    "project_operation": {"type": "string"},
                    "lease_id": {"type": "string"},
                    "project_root": {"type": "string"},
                },
                required=["structure"],
            ),
            handler=mlip_score_structure,
        ),
        ToolSpec(
            name="mlip_relax_short",
            description="Run a bounded MLIP relaxation on the configured target or execution_site=local. Local output is an exclusively created, unlabeled ExtXYZ or ASE .traj. Local Direct-axis constraints use orthogonal Cartesian projection for steps and forces. Check optimizer_active_dof, optimizer_converged and active_force_max_ev_per_angstrom separately from the raw force maximum. No mobile directions means null convergence; changing constraints requires a fresh relaxation.",
            input_schema=object_schema(
                {
                    "structure": {"type": "string"},
                    "output": {"type": "string"},
                    "target": {"type": "string"},
                    "model": {"type": "string"},
                    "weight_ref": {"type": "string"},
                    "task": {"type": "string"},
                    "steps": {"type": "integer", "minimum": 0, "maximum": 50},
                    "fmax": {"type": "number", "minimum": 0.001, "maximum": 1.0},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 1800},
                    "dry_run": {"type": "boolean"},
                    "authorization_ticket": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                    "project_lease_path": {"type": "string"},
                    "project_operation": {"type": "string"},
                    "lease_id": {"type": "string"},
                    "project_root": {"type": "string"},
                },
                required=["structure", "output"],
            ),
            handler=mlip_relax_short,
        ),
        ToolSpec(
            name="mlip_prepare_batch_manifest",
            description=(
                "Create a new remote CPU batch manifest without replacing an earlier run. "
                "Pin result.manifest_sha256 when reading or submitting the saved manifest."
            ),
            input_schema=object_schema(
                {
                    "structures": {"type": "array", "minItems": 1, "items": {"type": "string"}},
                    "manifest_path": {"type": "string"},
                    "target": {"type": "string"},
                    "operation": {"type": "string", "enum": ["score", "relax_short"]},
                    "model": {"type": "string"},
                    "weight_ref": {"type": "string"},
                    "task": {"type": "string"},
                    "steps": {"type": "integer", "minimum": 0, "maximum": 50},
                    "fmax": {"type": "number", "minimum": 0.001, "maximum": 1.0},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300},
                    "dry_run": {"type": "boolean"},
                    "authorization_ticket": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                    "project_lease_path": {"type": "string"},
                    "project_operation": {"type": "string"},
                    "lease_id": {"type": "string"},
                    "project_root": {"type": "string"},
                },
                required=["structures", "manifest_path"],
            ),
            handler=mlip_prepare_batch_manifest,
        ),
        ToolSpec(
            name="mlip_submit_batch",
            description=(
                "Create and execute a CPU-only MLIP batch in one call when structures are supplied. "
                "Omit structures for an unrun prepared manifest. Check status before retrying. "
                "Runs on the configured target without Slurm."
            ),
            input_schema=object_schema(
                {
                    "manifest_path": {"type": "string"},
                    "structures": {"type": "array", "minItems": 1, "items": {"type": "string"}},
                    "operation": {"type": "string", "enum": ["score", "relax_short"]},
                    "model": {"type": "string"},
                    "weight_ref": {"type": "string"},
                    "task": {"type": "string"},
                    "steps": {"type": "integer", "minimum": 0, "maximum": 50},
                    "fmax": {"type": "number", "minimum": 0.001, "maximum": 1.0},
                    "target": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 7200},
                    "dry_run": {"type": "boolean"},
                    "parameters": {"type": "object"},
                    "resources": {"type": "object"},
                    "task_id": {"type": "string"},
                    "authorization_ticket": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                    "project_lease_path": {"type": "string"},
                    "project_operation": {"type": "string"},
                    "lease_id": {"type": "string"},
                    "project_root": {"type": "string"},
                },
                required=["manifest_path"],
            ),
            handler=mlip_submit_batch,
        ),
        ToolSpec(
            name="mlip_batch_status",
            description="Read MLIP batch manifest/result status from the configured target.",
            input_schema=object_schema(
                {
                    "manifest_path": {"type": "string"},
                    "target": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300},
                    "dry_run": {"type": "boolean"},
                    "parameters": {"type": "object"},
                    "resources": {"type": "object"},
                    "task_id": {"type": "string"},
                    "authorization_ticket": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                    "project_lease_path": {"type": "string"},
                    "project_operation": {"type": "string"},
                    "lease_id": {"type": "string"},
                    "project_root": {"type": "string"},
                },
                required=["manifest_path"],
            ),
            handler=mlip_batch_status,
        ),
        ToolSpec(
            name="mlip_collect_batch_results",
            description="Collect MLIP batch JSONL results from the configured target as a structured summary.",
            input_schema=object_schema(
                {
                    "manifest_path": {"type": "string"},
                    "target": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300},
                    "dry_run": {"type": "boolean"},
                    "parameters": {"type": "object"},
                    "resources": {"type": "object"},
                    "task_id": {"type": "string"},
                    "authorization_ticket": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                    "project_lease_path": {"type": "string"},
                    "project_operation": {"type": "string"},
                    "lease_id": {"type": "string"},
                    "project_root": {"type": "string"},
                },
                required=["manifest_path"],
            ),
            handler=mlip_collect_batch_results,
        ),
        ToolSpec(
            name="mlip_compare_model_agreement",
            description=(
                "Compare relative energies and tie-aware ranks within each model and equal-composition "
                "comparison_group, including polymorphs. Review dft_review.candidate_ids and "
                "physical_agreement[].review_branches before pruning. For aligned endpoints also review "
                "aligned.summary.retain_candidates and frames[].endpoint_review_reasons for reported "
                "dissociation or identity conflicts. A declared force_error_limit_ev_per_angstrom also "
                "retains observed per-atom vector error exceedances for retrospective review, even "
                "when models agree. See frames[].force_outliers: dft_indices follows the supplied basis, "
                "active_dft_indices counts only projected exceedances. See summary.active_force_outlier_candidates. "
                "groups.*.active.dof_rmse divides projected squared errors by free DOF before taking the root "
                "(null if fixed); component_rmse uses 3N. Check dft_check.missed_by_all_models "
                "for shared top-k misses. Optional result_rows supported_elements checks "
                "declared coverage. For DFT supply model_ref (including head), geometry.species, ordered "
                "geometry_sha256 and constraints_sha256 on model rows. Optional forces_ev_per_angstrom "
                "requires force_basis=raw on both sides for DFT ranking. In aligned_frames set "
                "mask_basis=cartesian or direct for partial constraints. Active-only pairs are "
                "checked against the allowed subspace and excluded from raw comparisons. "
                "A first_force_reference with no same-frame energy can support force_only diagnostics, not ranking. "
                "Keep optimizer_steps and optimizer_converged on ML endpoints. Without true "
                "convergence, an optimizer record supports geometry only. "
                "Use eV and one energy_kind and energy_reference per model and comparison group. "
                "For endpoint energy drops align ml.dft_energy_kind and ml.dft_energy_reference "
                "with the DFT frame. Check dft_relaxation_drop_issue or energy_conflict_count. "
                "Include nonempty aligned_frames when using pair_plan. "
                "Conflicting source or SCF flags prevent a DFT "
                "comparison. For screens they leave the label unverified. Use real family IDs for calibration."
            ),
            input_schema=object_schema(
                {
                    "result_rows": {
                        "type": "array", "items": {"type": "object"},
                        "description": "Group by composition, charge, multiplicity, magnetic_state, "
                        "special_electronic_state and external_field. "
                        "Keep exact, trimmed, printable non-placeholder comparison_group, model and "
                        "candidate_id strings. Match DFT and screen IDs without numeric conversion. "
                        "Keep one weight digest, head, model_modal and config_sha256 per model within each group.",
                    },
                    "initial_screen": object_schema(
                        {
                            "comparison_group": {"type": "string"},
                            "initial_predictions": {
                                "type": "object", "minProperties": 2, "maxProperties": 16,
                                "description": "Set result_rows=[]; pass intact initial_predictions from one "
                                "structure screen (same atom IDs and fixed atoms; up to 128 atoms). "
                                "Ranks only these single points, not the full manifest.",
                            },
                            "adsorption": {
                                "type": "object", "required": ["adsorbate_indices"],
                                "description": "Shared zero-based mlip_score_structure adsorption policy. "
                                "Use ranges to identify anchors. Review raw and active forces by candidate.",
                            },
                        },
                        required=["comparison_group", "initial_predictions", "adsorption"],
                    ),
                    "atomic_delta_page": object_schema(
                        {
                            side: object_schema({
                                key: {"type": "string", "pattern": "^[a-f0-9]{64}$"}
                                for key in ("sha256", "index_sha256")
                            }, required=["sha256", "index_sha256"])
                            for side in ("previous", "current")
                        } | {
                            "offset": {"type": "integer", "minimum": 0},
                            "limit": {"type": "integer", "minimum": 0, "maximum": 128},
                        },
                        required=["previous", "current", "limit"],
                    ),
                    "atomic_detail_page": object_schema(
                        {
                            "sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
                            "index_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$",
                                             "description": "Pin the returned archive index and verify only blocks touched by this page."},
                            "candidate_id": {"type": "string", "minLength": 1,
                                             "description": "With index_sha256, use candidate-relative offset and limit."},
                            "offset": {"type": "integer", "minimum": 0},
                            "limit": {"type": "integer", "minimum": 0, "maximum": 512},
                        },
                        required=["sha256", "limit"],
                    ),
                    "abc_plan":{"type":"object","required":["origins","holdout_metals"],"description":"Plan A originals, B rigid scans and C relaxed endpoints. Each origin needs matching pair fields, initial geometry and active_mask, adsorption, height_scan and optional relaxed list. Provide rotation_group for known rotational families. Optional scored_scans accepts full per-weight mlip_score_structure receipts. An origin can set endpoint_pose_limits for orientation_change_deg or site_migration_A. Recover compact records from the verified details file. Attempts may carry hardware, observed dft_core_hours and endpoint_identity for completed attempts. The latest attempt yields observed_outcomes including right censoring. Pass abc and abc.tasks separately to paired screening. Missing labels remain pending."},
                    "compact":{"type":"boolean","description":"Omit detailed atom maps and per-group force metrics from aligned_frames. Use adsorbate_indices=[] for clean systems, otherwise supply adsorbate_indices and surface_indices in DFT order. Partial masks require mask_basis=cartesian or direct."},
                    "aligned_frames":{"type":"array","minItems":1,"items":{"type":"object"},
                        "description":"Set result_rows=[] for mapped batches. Each row needs comparison_group, candidate_id, ml with weight_ref, dft with settings_hash and converged, atom_map (DFT to ML zero-based), geometry_tolerance_angstrom, normal, near_zero_ev_per_angstrom and optional groups. Both frames need charge, magnetic_state, geometry (species, cell_angstrom, positions_angstrom, pbc), active_mask, force_basis=raw, forces_ev_per_angstrom. Same-frame energy_ev is required on both sides for ranking; omit unavailable energies for force_only diagnostics. For coadsorbates, rigid_groups partitions adsorbate_indices. Optional force_error_limit_ev_per_angstrom reports observed exceedances. Pass an intact structure screen initial_predictions[candidate_id] as ml for an initial single point. For same-frame diagnostics only, replace dft with dataset_reference={item,state}: item is one intact mlp_read_receipt dataset_export item; state supplies active_mask in exported geometry order, optional mask_basis, charge and magnetic_state. Use frame_id as candidate_id. A trajectory_reference can replace dft with candidate from MLP dynamics, a matching MLP label, state with active_mask/charge/magnetic_state and a pinned expected_sha256. For score={model_sha256,record} keep the original model_sha256 and ordered_geometry_sha256 in the record. Re-score legacy records in candidate order. State must agree with the label. Use numeric tolerances and vectors, boolean endpoint and dissociated flags, and nonblank site IDs. For endpoint=true give stable_substrate indices. An unverified electronic state permits geometry diagnostics only."},
                    "calibration": _calibration_schema(),
                    "pair_plan":{"type":"object","required":["arms","validity_rule","holdout_metals"],
                        "properties": {
                            "budget_comparisons": {
                                "type": "object",
                                "description": "Optional {comparison_group:{arm:{priority,budgets,cost_unit,target_recall,candidate_costs}}}. candidate_costs maps every candidate ID to a positive forecast cost in cost_unit. Each ordered budget is audited against the same labels. Measured costs remain downstream.",
                            },
                        },
                        "description":"For aligned_frames map arms B (scan) and/or C (preoptimization) to exact weight_ref. Include pair_id, initial_hash (sha256), parent_id, metal, facet, adsorbate, acceptance_rule and environment on each frame. With abc_structures_sha256, replay abc_plan in the same call and bind each prediction to its matching branch and weight. Branch review flags augment top-k retention before sampling. Supply dft.valid for a full census. To include missing references, set allow_pending_references=true, pin dft_settings_hash and mark pending rows reference_pending=true. Replay a fixed pool with expected_design_sha256={comparison_group:{arm:sha256}}. Add direct DFT and measured outcomes downstream."},
                    "screens": {
                        "type": "array", "minItems": 1, "items": {"type": "object"},
                        "description": "Use result_rows=[] for standalone audits. Supply composition, model_version, dft_settings_hash, validity_rule, k, degeneracy_ev, candidates with candidate_id, kept, valid (null if unknown), optional dft_ev. Exact aliases use duplicate_of and matching structure_sha256 before sampling. For stratified_srswor include stratum and inclusion_probability or draw={seed,rejected_per_stratum}. For a previously recorded stratified draw, omit draw and provide sampled and inclusion_probability on every representative. The probability must equal the original sampled fraction in its stratum. A withdrawn label is valid=null with sampled=true. For independent_bernoulli give each candidate its fixed inclusion_probability and observed sampled boolean. Optional selection_stages and first_rejected_stage stratify by the first rejection. Optional detail_page={limit,offset,expected_sha256} bounds returned candidate detail. Limit 0 gives counts only. Page digests change when labels change. Optional budget_comparison={priority,budgets,cost_unit,target_recall} applies an ordered candidate ID prefix to each increasing budget using positive per-candidate cost. Shared DFT labels give paired finite-pool risk and recall bounds. For a pinned unpaged draw, static_preview={project_root,poscar_paths,periodic_boundary_flags,kpoints} returns read-only static_preview_calls by pending candidate ID; supply relative paths and frozen POSCAR structure_sha256 values. Requires matching static preview dft_settings_hash.",
                    },
                    "dft_rows": {
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "type": "object",
                            "required": [
                                "comparison_group",
                                "candidate_id",
                                "geometry_sha256",
                                "constraints_sha256",
                                "energy_ev",
                                "settings_hash",
                                "converged",
                                "status",
                            ],
                        },
                        "description": (
                            "One converged=true, status=ok or executed DFT energy per candidate. "
                            "Use a common settings_hash per group. Include metal, species_label, facet and "
                            "parent_id for grouped errors and ranking. For retrospective top-k survival, "
                            "match charge and magnetic_state and supply independent_label=true, a common "
                            "survival_rule and boolean survived on each selected DFT row. Missing labels "
                            "withhold the fraction. Caller-supplied references only."
                        ),
                    },
                    "height_tolerance_A": {"type": "number", "minimum": 0},
                    "force_floor_eV_A": {"type": "number", "minimum": 0},
                    "tie_tolerance_ev": {"type": "number", "minimum": 0, "maximum": 1},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 128},
                },
                required=["result_rows"],
            ),
            handler=mlip_compare_model_agreement,
        ),
    ]
    from chem_compute_ml.local_runtime import LOCAL_FIELDS

    for specification in specifications:
        if specification.name in {
            "mlip_runtime_profile",
            "mlip_select_model_weight",
            "mlip_score_structure",
            "mlip_relax_short",
        }:
            specification.input_schema["properties"].update(LOCAL_FIELDS)
        if specification.name in {"mlip_prepare_batch_manifest", "mlip_submit_batch"}:
            specification.input_schema["properties"]["structure_sha256"] = {
                "type": "array", "minItems": 1, "items": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
                "description": "Optional SHA-256 of each complete structure file, in structures order. "
                               "Checked on target before creation and on reopen; dry_run checks no file bytes. "
                               "Reopen with manifest_sha256 to protect these pins.",
            }
        if specification.name in {"mlip_submit_batch", "mlip_batch_status", "mlip_collect_batch_results"}:
            specification.input_schema["properties"]["manifest_sha256"] = {
                "type": "string", "pattern": "^[a-f0-9]{64}$",
                "description": "Expected SHA-256 of a saved manifest. Omit for a new batch.",
            }
        if specification.name in {"mlip_score_structure", "mlip_relax_short"}:
            specification.input_schema["properties"].update({
                "adsorption": {"type": "object", "required":["adsorbate_indices"], "description": "Local ASE zero-based adsorbate_indices, optional fragments partition for coadsorption, surface_indices, normal, layers, axis, site_A, ranges by sorted element pair (distance/radii sum), required_contacts, reference_coordinates, force limits."},
                "expected_input_sha256": {
                    "type": "string", "pattern": "^[a-f0-9]{64}$",
                    "description": "Pin the complete local structure file, including frames outside the selected window.",
                },
                "threads": {"type":"integer","minimum":1},
                "checkpoint": {"type":"boolean","description":"Reuse matching per-frame checkpoints under the local evidence root."},
                "atomic_archive": {"type": "boolean", "description": "With compact=true, write local ordered Cartesian vectors for atomic_detail_page reads."},
                "compact": {"type":"boolean","description":"Local compact receipts include details_path and details_sha256. With adsorption, read records[].adsorption_summary for geometry, raw and active forces, advice and relaxation identity changes."},
            })
        if specification.name == "mlip_relax_short":
            specification.input_schema["properties"]["output"]["description"] = (
                "Local: new unlabeled ExtXYZ by default. Choose .traj for ASE trajectory output "
                "to retain FixScaled direct-axis constraints. For a reviewed ABC arm C proposal, "
                "pass mlip_frame={output_sha256, structure_sha256} to structure_convert_with_ase "
                "instead of a frame index (.traj to VASP). Remote format is unchanged."
            )
            specification.input_schema["properties"]["expected_weight_sha256"] = {
                "type": "string", "pattern": "^[0-9a-f]{64}$",
                "description": "Pin the local weight digest for the relaxation and first-frame reuse.",
            }
        if specification.name == "mlip_score_structure":
            specification.input_schema["properties"]["model_workers"] = {
                "type": "integer", "enum": [1, 2],
                "description": "Concurrent local weight_refs, default 1. Two workers require explicit threads per weight and cannot share max_new_frames_total. Return model receipts in request order.",
            }
            specification.input_schema["properties"]["candidate_groups"] = {
                "type": "array", "minItems": 1, "maxItems": 128,
                "items": {"type": "string", "minLength": 1},
                "description": "Local score only. One group per selected frame. Match composition, periodicity, and constraints within each group, including species order when constrained. All groups use one calculator recipe. Incompatible with adsorption policies.",
            }
            specification.input_schema["properties"]["result_view"] = {
                "type": "string",
                "enum": ["summary"],
                "description": "Local only. Return counters, frame timing totals and digest-pinned details. Summary files omit per-frame timing and reuse flags to share identical predictions across runs.",
            }
            frame_range = object_schema(
                {
                    "offset": {"type": "integer", "minimum": 0},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 128},
                },
                required=["offset", "limit"],
            )
            frame_range["description"] = "Local scores only. Select an ordered window in a multi-frame file. Candidate IDs preserve the original indices. Use checkpoint to reuse unchanged frames across windows."
            specification.input_schema["properties"]["frame_range"] = frame_range
            specification.input_schema["properties"]["max_new_frames"]={"type":"integer","minimum":0,"maximum":128,"description":"Local checkpoint only. Maximum fresh frames per weight per call. Resume partial batches before ranking."}
            specification.input_schema["properties"]["max_new_frames_total"] = {
                "type": "integer", "minimum": 0,
                "description": "Total fresh-frame budget across local weight_refs. Requires checkpoint.",
            }
            fingerprint = {"type": "string", "pattern": "^[0-9a-f]{64}$"}
            specification.input_schema["properties"]["expected_weight_sha256"] = {
                "oneOf": [fingerprint, {"type": "object", "additionalProperties": fingerprint}],
                "description": "Pin a local weight digest or the exact digest for each weight_ref.",
            }
            specification.input_schema["properties"]["height_scan"] = {
                "type":"object","required":["offsets_A","budget"],
                "properties": {
                    "min_lateral_image_distance": {
                        "type": "number", "minimum": 0,
                        "description": "Optional minimum adsorbate self-image clearance in Å along periodic a/b "
                                       "translations. Retain failing poses as alternatives, not isolated minima.",
                    },
                    "minimum_tie_tolerance_eV": {
                        "type": "number", "minimum": 0,
                        "description": "Retain sampled height points within this tolerance of the lowest reported energy.",
                    },
                },
                "description":"Local rigid adsorption offsets along normal (increasing Å), total budget <=128 and optional adaptive=true. Perturbations use z_A, optional tangent lateral_A and either angle_deg about the surface normal or a Cartesian rotation_vector_deg (axis times angle, norm <=180) about the molecular center of mass. surface_steps reserves adaptive path bisections before height refinement. plateau={points,spread_eV,max_force_eV_A}.",
            }
    return specifications


def mlip_runtime_profile(arguments: JsonDict) -> JsonDict:
    if arguments.get("availability_only"):
        from chem_compute_ml.mlip_availability import local_mlip_availability

        if arguments.get("execution_site") != "local" or arguments.get("load_models"):
            return {"status": "blocked", "code": "mlip_availability_requires_local_metadata_mode"}
        return local_mlip_availability(arguments)
    if arguments.get("execution_site") == "local":
        from chem_compute_ml.local_runtime import local_profile

        return local_profile(live_probe=arguments.get("live_probe",False))
    profile = {
        "status": "ok"
        if REMOTE_RUNTIME_ROOT
        and (optional_string(arguments.get("target")) or REMOTE_DEFAULT_TARGET)
        else "needs_configuration",
        "target": optional_string(arguments.get("target")) or REMOTE_DEFAULT_TARGET or None,
        "runtime_root": REMOTE_RUNTIME_ROOT,
        "defaults": MODEL_DEFAULTS,
        "python_runtimes": MODEL_PYTHONS if REMOTE_RUNTIME_ROOT else {},
        "weights": WEIGHTS if REMOTE_RUNTIME_ROOT else {},
        "batch_mode": "remote CPU process, no Slurm submission",
        "evidence_boundary": EVIDENCE_BOUNDARY,
        "can_promote_to_success": False,
    }
    if not arguments.get("live_probe"):
        return profile
    probe_python = quote_linux(MODEL_PYTHONS["chgnet"])
    remote_command = "bash -lc " + quote_linux(
        f"if [ ! -x {probe_python} ]; then "
        """echo '{"status":"blocked","failure_class":"mlip_probe_python_unavailable"}'; exit 127; fi; """
        f"MLIP_RUNTIME_ROOT={quote_linux(REMOTE_RUNTIME_ROOT)} "
        # Run with a runtime env Python: the script's `env python3` shebang can resolve
        # to an old system interpreter (e.g. 3.6) that lacks importlib.metadata.
        f"{probe_python} "
        f"{quote_linux(REMOTE_RUNTIME_ROOT + '/scripts/mlip_probe.py')}"
        + (" --load-models" if arguments.get("load_models") else "")
    )
    live = _run_mlip_remote_command(
        arguments=arguments,
        remote_command=remote_command,
        timeout_seconds=_bounded_int(
            arguments.get("timeout_seconds"), default=240, minimum=1, maximum=600
        ),
        tool_id="mlip_probe",
        side_effect_level="P3_remote_read",
        selection=None,
    )
    if live["status"] != "ok":
        live["profile"] = profile
        return live
    profile["live_probe"] = live["result"]
    profile["remote_execution"] = live["remote_execution"]
    return profile


def _report_state_scope(receipt: JsonDict) -> JsonDict:
    """Attach catalog information outside the original worker records and digests."""
    from chem_compute_ml.mlip_model_selection import selection_capabilities

    for item in receipt.get("models", [receipt]):
        recipe = item.get("selection")
        if isinstance(recipe, dict) and "applicability" in recipe:
            item["state_capabilities"] = selection_capabilities(recipe)
    return receipt


def mlip_score_structure(arguments: JsonDict) -> JsonDict:
    if "weight_refs" in arguments:
        if arguments.get("execution_site") != "local":
            return {"status": "blocked", "blockers": ["weight_refs_require_execution_site_local"]}
        from chem_compute_ml.local_runtime import local_score_many

        return _report_state_scope(local_score_many(arguments))
    if {"force_floor_eV_A", "top_k", "tie_tolerance_ev"} & arguments.keys():
        return {"status": "blocked", "blockers": ["comparison_options_require_weight_refs"]}
    if "model_workers" in arguments:
        return {"status": "blocked", "blockers": ["model_workers_require_local_weight_refs"]}
    if "max_new_frames_total" in arguments:
        return {"status": "blocked", "blockers": ["joint_frame_budget_requires_weight_refs"]}
    if arguments.get("execution_site") == "local":
        from chem_compute_ml.local_runtime import local_inference

        return _report_state_scope(local_inference(arguments))
    if {"adsorption","threads","checkpoint","compact","atomic_archive","height_scan","frame_range","candidate_groups","max_new_frames","expected_input_sha256","expected_weight_sha256","result_view"} & arguments.keys():
        return {"status":"blocked","blockers":["local_options_require_execution_site_local"]}
    selection = mlip_select_model_weight(arguments)
    if selection["status"] != "ok":
        return selection
    script = f"{REMOTE_RUNTIME_ROOT}/scripts/mlip_score_dispatch.py"
    remote_args = [
        MODEL_PYTHONS[selection["model"]],
        script,
        str(arguments["structure"]),
        "--model",
        selection["model"],
        "--model-ref",
        selection["weight_ref"],
    ]
    return _run_mlip_remote_tool(
        arguments=arguments,
        command_args=remote_args,
        timeout_seconds=_bounded_int(
            arguments.get("timeout_seconds"), default=600, minimum=1, maximum=1200
        ),
        tool_id="mlip_score_structure",
        side_effect_level="P3_remote_read",
        selection=selection,
    )


def mlip_relax_short(arguments: JsonDict) -> JsonDict:
    if arguments.get("execution_site") == "local":
        from chem_compute_ml.local_runtime import local_inference

        return _report_state_scope(local_inference(arguments, relax=True))
    if {"adsorption","threads","checkpoint","compact","atomic_archive","expected_input_sha256","expected_weight_sha256"} & arguments.keys():
        return {"status":"blocked","blockers":["local_options_require_execution_site_local"]}
    selection = mlip_select_model_weight(arguments)
    if selection["status"] != "ok":
        return selection
    script = (
        f"{REMOTE_RUNTIME_ROOT}/scripts/mlip_relax_dispatch.py"
        if selection["model"] in {"mace", "matgl"}
        else f"{REMOTE_RUNTIME_ROOT}/scripts/mlip_relax_short.py"
    )
    steps = _bounded_int(arguments.get("steps"), default=20, minimum=0, maximum=50)
    fmax = _bounded_float(arguments.get("fmax"), default=0.08, minimum=0.001, maximum=1.0)
    remote_args = [
        MODEL_PYTHONS[selection["model"]],
        script,
        str(arguments["structure"]),
        "--model",
        selection["model"],
        "--model-ref",
        selection["weight_ref"],
        "--steps",
        str(steps),
        "--fmax",
        str(fmax),
    ]
    if optional_string(arguments.get("output")):
        remote_args.extend(["--output", str(arguments["output"])])
    return _run_mlip_remote_tool(
        arguments=arguments,
        command_args=remote_args,
        timeout_seconds=_bounded_int(
            arguments.get("timeout_seconds"), default=900, minimum=1, maximum=1800
        ),
        tool_id="mlip_relax_short",
        side_effect_level="P4_remote_file_write",
        selection=selection,
    )


def _invalid_batch_pins(arguments: JsonDict) -> bool:
    pins = arguments.get("structure_sha256")
    items = arguments.get("structures")
    return "structure_sha256" in arguments and (
        not isinstance(pins, list) or not isinstance(items, list) or len(pins) != len(items)
        or any(not isinstance(pin, str) or not re.fullmatch("[a-f0-9]{64}", pin) for pin in pins)
    )


def _mlip_batch_manifest(arguments: JsonDict, selection: JsonDict) -> JsonDict:
    structures = [str(item) for item in arguments.get("structures") or []]
    manifest_path = str(arguments["manifest_path"])
    return {
        "schema_version": "chem_mlip_batch_manifest.v1",
        "created_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "operation": str(arguments.get("operation") or "score"),
        "model": selection["model"],
        "weight_ref": selection["weight_ref"],
        "task": optional_string(arguments.get("task")),
        "structures": structures,
        **({"structure_sha256": arguments["structure_sha256"]} if "structure_sha256" in arguments else {}),
        "steps": _bounded_int(arguments.get("steps"), default=20, minimum=0, maximum=50),
        "fmax": _bounded_float(arguments.get("fmax"), default=0.08, minimum=0.001, maximum=1.0),
        "results_path": manifest_path + ".results.jsonl",
        "summary_path": manifest_path + ".summary.json",
        "evidence_boundary": EVIDENCE_BOUNDARY,
    }


def _batch_input_guard() -> str:
    """Same target-side check before writing and before dispatching a saved manifest."""
    return f"""import re, stat

def reject(reason, index=None):
    error = dict(status='blocked', failure_class=reason)
    if index is not None:
        error['structure_index_zero_based'] = index
    print(json.dumps(error))
    raise SystemExit(2)

root = pathlib.Path({REMOTE_MLIP_ROOT!r}).resolve()
lease = pathlib.Path(os.environ.get('CHEM_MLIP_LEASE_ROOT', str(root))).resolve()
def confined(candidate):
    parents = candidate.resolve().parents
    return root in parents and lease in parents

def check_structures(payload, history=False):
    def issue(reason, index):
        if not history:
            reject(reason, index)
        return dict(status="unverified", failure_class=reason, structure_index_zero_based=index)

    items = payload.get('structures')
    if not isinstance(items, list) or not items:
        reject('mlip_batch_structures_required')
    for item in items:
        if not isinstance(item, str) or not os.path.isabs(item) or not confined(pathlib.Path(item)):
            reject('mlip_batch_input_outside_scope')
    if 'structure_sha256' not in payload:
        return dict(status="unpinned")
    pins = payload['structure_sha256']
    if (not isinstance(pins, list) or len(pins) != len(items)
            or any(not isinstance(p, str) or not re.fullmatch('[a-f0-9]{{64}}', p) for p in pins)):
        reject('mlip_batch_structure_sha256_invalid')
    for index, (item, pin) in enumerate(zip(items, pins)):
        structure = pathlib.Path(item)
        if structure.is_symlink() or not structure.is_file():
            return issue('mlip_batch_structure_file_required', index)
        h = hashlib.sha256()
        try:
            with os.fdopen(os.open(structure, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    return issue('mlip_batch_structure_file_required', index)
                for block in iter(lambda: stream.read(1048576), b''):
                    h.update(block)
        except OSError:
            return issue('mlip_batch_structure_file_required', index)
        if h.hexdigest() != pin:
            return issue('mlip_batch_structure_digest_mismatch', index)
    return dict(status='matched', file_count=len(items))
"""


def _mlip_batch_manifest_script(
    manifest_path: str, manifest: JsonDict, *, emit_receipt: bool = True
) -> str:
    contents = json.dumps(manifest, indent=2, sort_keys=True)
    return "\n".join(
        [
            "set -euo pipefail",
            f"mkdir -p {quote_linux(str(Path(manifest_path).parent))}",
            "python3 - <<'PY'",
            "import hashlib, json, os, pathlib",
            f"path = pathlib.Path({manifest_path!r})",
            f"contents = {contents!r}",
            "payload = json.loads(contents)",
            _batch_input_guard(),
            "if 'structure_sha256' in payload: check_structures(payload)",
            "try:",
            "    if any(os.path.lexists(payload[key]) for key in ('summary_path', 'results_path')):",
            "        raise FileExistsError",
            "    with path.open('x', encoding='utf-8') as stream: stream.write(contents)",
            "except FileExistsError:",
            "    print(json.dumps(dict(status='blocked', failure_class='mlip_batch_path_exists')))",
            "    raise SystemExit(2)",
            # A silent runner must not inherit a successful preparation receipt.
            "" if emit_receipt else "raise SystemExit(0)",
            "print(json.dumps(dict(status='ok', manifest_path=str(path),",
            "    manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),",
            "    structure_sha256_checked='structure_sha256' in payload,",
            "    task_count=len(payload['structures']), summary_path=payload['summary_path'],",
            "    results_path=payload['results_path'])))",
            "PY",
        ]
    )


def mlip_prepare_batch_manifest(arguments: JsonDict) -> JsonDict:
    if _invalid_batch_pins(arguments):
        return {"status": "blocked", "blockers": ["mlip_batch_structure_sha256_invalid"]}
    if not arguments.get("structures"):
        return {"status": "blocked", "blockers": ["mlip_batch_structures_required"]}
    selection = mlip_select_model_weight(arguments)
    if selection["status"] != "ok":
        return selection
    manifest = _mlip_batch_manifest(arguments, selection)
    manifest_path = str(arguments["manifest_path"])
    path_check = _validate_mlip_paths([manifest_path, *manifest["structures"]])
    if path_check:
        return path_check
    script = _mlip_batch_manifest_script(manifest_path, manifest)
    return _run_mlip_remote_shell_script(
        arguments=arguments,
        script=script,
        timeout_seconds=_bounded_int(
            arguments.get("timeout_seconds"), default=120, minimum=1, maximum=300
        ),
        tool_id="mlip_prepare_batch_manifest",
        side_effect_level="P4_remote_file_write",
        selection=selection,
    )


def _batch_read_guard(arguments: JsonDict, *, run: bool, digest: str | None = None) -> str:
    """Validate saved inputs before the deployed runner opens its output paths."""
    expected = digest or arguments.get("manifest_sha256")
    selection = {
        key: arguments[key] for key in ("weight_ref", "operation", "steps", "fmax")
        if key in arguments
    }
    if arguments.get("model"):
        selection["model"] = _normalize_model(arguments["model"])
    ready = {
        model: [name for name, record in weights.items() if record["status"] == "ready"]
        for model, weights in WEIGHTS.items()
    }
    return f"""model=$(python3 - <<'PY'
import hashlib, json, os, pathlib

{_batch_input_guard()}
source = pathlib.Path({arguments['manifest_path']!r})
if source.is_symlink() or not confined(source) or not source.is_file():
    reject('mlip_manifest_path_invalid')
raw = source.read_bytes()
expected = {expected!r}
if expected and hashlib.sha256(raw).hexdigest() != expected:
    reject('mlip_manifest_digest_mismatch')
try:
    payload = json.loads(raw.decode('utf-8'))
except ValueError:
    reject('mlip_manifest_invalid')
if not isinstance(payload, dict) or payload.get('operation', 'score') not in ('score', 'relax_short'):
    reject('mlip_manifest_invalid')
if {run!r}:
    ready = {ready!r}
    if payload.get('weight_ref') not in ready.get(str(payload.get('model')), []):
        reject('mlip_manifest_weight_unavailable')
    if any(payload.get(key) != value for key, value in {selection!r}.items()):
        reject('mlip_manifest_request_mismatch')
    steps, fmax = payload.get('steps', 20), payload.get('fmax', 0.08)
    if type(steps) is not int or not 0 <= steps <= 50:
        reject('mlip_manifest_invalid')
    if type(fmax) not in (int, float) or not 0.001 <= fmax <= 1:
        reject('mlip_manifest_invalid')
review = check_structures(payload, history={not run!r})
for key, extension in [('results_path', '.results.jsonl'), ('summary_path', '.summary.json')]:
    sidecar = str(source) + extension
    if payload.get(key, sidecar) != sidecar or os.path.islink(sidecar):
        reject('mlip_batch_output_path_invalid')
    if {run!r} and os.path.lexists(sidecar):
        reject('mlip_batch_path_exists')
print(payload.get('model', '') if {run!r} else json.dumps(review))
PY
) || {{ printf '%s\\n' "$model"; exit 2; }}"""


def mlip_submit_batch(arguments: JsonDict) -> JsonDict:
    if _invalid_batch_pins(arguments):
        return {"status": "blocked", "blockers": ["mlip_batch_structure_sha256_invalid"]}
    manifest_path = str(arguments["manifest_path"])
    selection = None
    manifest = None
    preparation_script = ""
    if "structures" in arguments:
        if "manifest_sha256" in arguments:
            return {"status": "blocked", "blockers": ["digest_requires_saved_manifest"]}
        if not arguments.get("structures"):
            return {"status": "blocked", "blockers": ["mlip_batch_structures_required"]}
        selection = mlip_select_model_weight(arguments)
        if selection["status"] != "ok":
            return selection
        manifest = _mlip_batch_manifest(arguments, selection)
        preparation_script = _mlip_batch_manifest_script(manifest_path, manifest, emit_receipt=False)
    digest = (
        hashlib.sha256(json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")).hexdigest()
        if manifest is not None else None
    )
    library = os.environ.get("CHEM_MLIP_MATGL_LIBRARY_PATH")
    matgl_env = f"; export LD_LIBRARY_PATH={quote_linux(library)}" if library else ""
    script = "\n".join(
        [
            "set -euo pipefail",
            preparation_script,
            f"lock={quote_linux(manifest_path + '.running')}",
            'mkdir -- "$lock" || { echo \'{"status":"blocked","failure_class":"mlip_batch_busy"}\'; exit 2; }',
            """trap 'rmdir -- "$lock"' EXIT""",
            _batch_read_guard(arguments, run=True, digest=digest),
            'case "$model" in',
            *[
                f"  {model}) py={quote_linux(python)}{matgl_env if model == 'matgl' else ''} ;;"
                for model, python in MODEL_PYTHONS.items()
            ],
            '  *) echo "{\\"status\\":\\"failed\\",\\"failure_class\\":\\"unknown_model_in_manifest\\"}"; exit 2 ;;',
            "esac",
            """test -x "$py" || { echo '{"status":"blocked","failure_class":"mlip_batch_python_unavailable"}'; exit 127; }""",
            f'export MLIP_RUNTIME_ROOT={quote_linux(REMOTE_RUNTIME_ROOT)}',
            f'"$py" {quote_linux(REMOTE_RUNTIME_ROOT + "/scripts/mlip_batch.py")} run {quote_linux(manifest_path)}',
        ]
    )
    result = _run_mlip_remote_shell_script(
        arguments=arguments,
        script=script,
        timeout_seconds=_bounded_int(
            arguments.get("timeout_seconds"), default=3600, minimum=1, maximum=7200
        ),
        tool_id="mlip_submit_batch",
        side_effect_level="P4_remote_file_write",
        selection=selection,
    )
    if manifest is not None and result.get("status") in ("ok", "partial"):
        result.update(
            {
                "manifest_path": manifest_path,
                "manifest_sha256": digest,
                "task_count": len(manifest["structures"]),
            }
        )
    return result


def mlip_batch_status(arguments: JsonDict) -> JsonDict:
    return _read_batch(arguments, "status", "mlip_batch_status")


def mlip_collect_batch_results(arguments: JsonDict) -> JsonDict:
    return _read_batch(arguments, "collect", "mlip_collect_batch_results")


def _read_batch(arguments: JsonDict, operation: str, tool_id: str) -> JsonDict:
    remote_args = [
        "env",
        f"MLIP_RUNTIME_ROOT={REMOTE_RUNTIME_ROOT}",
        f"{REMOTE_RUNTIME_ROOT}/scripts/mlip_batch.py",
        operation,
        str(arguments["manifest_path"]),
    ]
    result = _run_mlip_remote_shell_script(
        arguments=arguments,
        script="\n".join([
            _batch_read_guard(arguments, run=False),
            # A non-JSON prefix cannot masquerade as a successful runner receipt.
            """printf 'MLIP_INPUTS=%s\\n' "$model" """,
            quote_linux_args(remote_args),
        ]),
        timeout_seconds=_bounded_int(
            arguments.get("timeout_seconds"), default=120, minimum=1, maximum=300
        ),
        tool_id=tool_id,
        side_effect_level="P3_remote_read",
        selection=None,
    )
    # Historical outputs remain accessible after input replacement/removal.
    # Never present them as validated against the current structures.
    remote = result.get("remote_execution") or {}
    batch = result.get("result")
    if isinstance(batch, dict) and result.get("status") in ("ok", "partial"):
        line = str(remote.get("stdout", "")).partition("\n")[0]
        review = {"status": "unverified"}
        if line.startswith("MLIP_INPUTS="):
            with contextlib.suppress(ValueError, RecursionError):
                review = parse_json_record(line.removeprefix("MLIP_INPUTS="))
        batch["structure_file_review"] = review
        if review.get("status") not in ("matched", "unpinned"):
            result["status"] = "partial"
            batch.update(historical_status=batch.get("status"), status="partial")
    return result


def project_batch_receipt(
    job_context: JsonDict,
    *,
    execution_performed: bool,
    blockers: list[Any],
    manifest_path: str | None = None,
) -> JsonDict:
    """One completion rule shared by both project application adapters."""
    batch = job_context.get("result")
    batch = batch if isinstance(batch, dict) else {}
    summary = {
        key: job_context.get(key, batch.get(key))
        for key in (
            "manifest_path",
            "manifest_sha256",
            "task_count",
            "summary_path",
            "results_path",
            "status_counts",
            "model",
            "operation",
        )
        if key in job_context or key in batch
    }
    if manifest_path is not None:
        summary["remote_manifest_path"] = summary.get("manifest_path")
        summary["manifest_path"] = manifest_path
    counts = batch.get("status_counts") or {}
    remote_execution = job_context.get("remote_execution")
    completed = bool(
        execution_performed
        and isinstance(remote_execution, dict)
        and remote_execution.get("status") == "completed"
        and batch.get("status") in {"completed", "ok"}
        and not (blockers or batch.get("blockers"))
        and not any(batch.get(key) for key in ("failed", "unknown", "errors"))
        and isinstance(counts, dict)
        and not any(
            count
            for state, count in counts.items()
            if str(state).lower() in {"failed", "error", "unknown", "blocked"}
        )
    )
    return {"result_summary": summary, "mlip_batch_completed": completed}


def _bounded_int(value: Any, *, default: int, minimum: int, maximum: int) -> int:
    if value is None or isinstance(value, bool):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, parsed))


def _bounded_float(value: Any, *, default: float, minimum: float, maximum: float) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, parsed))


def _validate_mlip_authorization(
    arguments: JsonDict, *, action: str, remote_paths: list[str] | None = None
) -> JsonDict:
    token = optional_string(arguments.get("authorization_ticket"))
    ticket_path = optional_string(arguments.get("authorization_ticket_path"))
    if token:
        return {
            "status": "denied",
            "mode": "inline",
            "action": action,
            "blockers": ["authorization_ticket_path_required"],
        }
    project_lease_path = optional_string(arguments.get("project_lease_path"))
    project_operation = optional_string(arguments.get("project_operation"))
    if project_lease_path and project_operation:
        return validate_project_lease_scope(
            arguments,
            target=optional_string(arguments.get("target")),
            engine="ml",
            operation=project_operation,
            remote_paths=remote_paths or [],
            resources=(
                arguments.get("resources") if isinstance(arguments.get("resources"), dict) else None
            ),
        )
    if ticket_path:
        path = Path(ticket_path).resolve()
        if path.exists():
            checked = validate_authorization_ticket_scope(
                ticket_path=str(path),
                command_candidates=[action, "mlip", "python3"],
                target=optional_string(arguments.get("target")),
                remote_paths=remote_paths or [],
            )
            checked["action"] = action
            return checked
    return {"status": "missing", "action": action}


def _mlip_authorization_block(
    arguments: JsonDict, *, action: str, side_effect_level: str, remote_paths: list[str]
) -> JsonDict | None:
    mode = active_execution_mode()
    if mode in {ExecutionMode.ASSIST, ExecutionMode.REPRODUCIBLE} and (
        side_effect_level == "P3_remote_read"
        or (action == "mlip_relax_short" and side_effect_level == "P4_remote_file_write")
    ):
        return None
    authorization = _validate_mlip_authorization(
        arguments, action=action, remote_paths=remote_paths
    )
    if authorization.get("status") == "authorized":
        return None
    return {
        "status": "BLOCK",
        "failure_class": "authorization_required",
        "blockers": ["authorization_ticket_required"],
        "authorization": authorization,
        "tool_id": action,
        "side_effect_level": side_effect_level,
        "evidence_boundary": EVIDENCE_BOUNDARY,
        "can_promote_to_success": False,
    }


def _run_mlip_remote_tool(
    *,
    arguments: JsonDict,
    command_args: list[str],
    timeout_seconds: int,
    tool_id: str,
    side_effect_level: str,
    selection: JsonDict | None,
) -> JsonDict:
    command_args = ["env", f"MLIP_RUNTIME_ROOT={REMOTE_RUNTIME_ROOT}", *command_args]
    if (
        selection
        and selection.get("model") == "matgl"
        and (library_path := os.environ.get("CHEM_MLIP_MATGL_LIBRARY_PATH"))
    ):
        command_args = [
            "env",
            f"LD_LIBRARY_PATH={library_path}",
            *command_args,
        ]
    remote_command = "bash -lc " + quote_linux(
        "set -euo pipefail; "
        + (
            f"test ! -e {quote_linux(str(arguments['output']))}; "
            if tool_id == "mlip_relax_short" and optional_string(arguments.get("output"))
            else ""
        )
        + f"cd {quote_linux(REMOTE_MLIP_ROOT)} && "
        + quote_linux_args(command_args)
    )
    return _run_mlip_remote_command(
        arguments=arguments,
        remote_command=remote_command,
        timeout_seconds=timeout_seconds,
        tool_id=tool_id,
        side_effect_level=side_effect_level,
        selection=selection,
    )


def _run_mlip_remote_shell_script(
    *,
    arguments: JsonDict,
    script: str,
    timeout_seconds: int,
    tool_id: str,
    side_effect_level: str,
    selection: JsonDict | None,
) -> JsonDict:
    remote_command = "bash -lc " + quote_linux(
        f"set -euo pipefail; cd {quote_linux(REMOTE_MLIP_ROOT)}; " + script
    )
    return _run_mlip_remote_command(
        arguments=arguments,
        remote_command=remote_command,
        timeout_seconds=timeout_seconds,
        tool_id=tool_id,
        side_effect_level=side_effect_level,
        selection=selection,
    )


def _run_mlip_remote_command(
    *,
    arguments: JsonDict,
    remote_command: str,
    timeout_seconds: int,
    tool_id: str,
    side_effect_level: str,
    selection: JsonDict | None,
) -> JsonDict:
    mode = active_execution_mode()
    if not REMOTE_RUNTIME_ROOT.startswith("/") or not REMOTE_MLIP_ROOT.startswith("/"):
        return {
            "status": "BLOCK",
            "failure_class": "remote_runtime_not_configured",
            "blockers": ["configure_CHEM_MLIP_RUNTIME_ROOT_and_CHEM_MLIP_REMOTE_ROOT"],
        }
    remote_paths = _mlip_requested_paths(arguments)
    path_check = _validate_mlip_paths(remote_paths)
    guard_lines = [
        "set -euo pipefail",
        f"root=$(readlink -f -- {quote_linux(REMOTE_MLIP_ROOT)})",
    ]
    for path in remote_paths:
        guard_lines.extend(
            [
                f"resolved=$(readlink -m -- {quote_linux(path)})",
                '[ "$resolved" = "$root" ] || case "$resolved" in "$root"/*) ;; *) echo REMOTE_PATH_OUTSIDE_ROOT >&2; exit 64;; esac',
            ]
        )
    guard_lines.append(f"cd {quote_linux(REMOTE_MLIP_ROOT)}")
    guarded_command = "bash -lc " + quote_linux("; ".join(guard_lines) + "; " + remote_command)
    if path_check:
        path_check.update(
            {
                "tool_id": tool_id,
                "side_effect_level": side_effect_level,
                "command_preview": guarded_command,
                "selection": selection,
                "evidence_boundary": EVIDENCE_BOUNDARY,
                "can_promote_to_success": False,
            }
        )
        return path_check
    project_record_args = None
    if arguments.get("project_lease_path") and arguments.get("project_operation"):
        authorization = _validate_mlip_authorization(
            arguments, action=tool_id, remote_paths=remote_paths
        )
        if authorization.get("status") != "authorized":
            return {
                "status": "BLOCK",
                "failure_class": "authorization_required",
                "blockers": list(authorization.get("blockers") or ["project_lease_required"]),
                "authorization": authorization,
                "tool_id": tool_id,
                "side_effect_level": side_effect_level,
                "command_preview": guarded_command,
                "selection": selection,
                "evidence_boundary": EVIDENCE_BOUNDARY,
                "can_promote_to_success": False,
            }
        if lease_root := authorization.get("remote_root"):
            guarded_command = (
                f"export CHEM_MLIP_LEASE_ROOT={quote_linux(str(lease_root))}; " + guarded_command
            )
        project_record_args = {
            "project_lease_path": authorization.get("lease_path"),
            "lease_id": authorization.get("lease_id"),
            "project_root": arguments.get("project_root"),
            "run_id": str(arguments.get("run_id") or f"{tool_id}.{uuid.uuid4().hex}"),
            "operation": str(arguments["project_operation"]),
            "action": tool_id,
            "engine": "ml",
            "target": normalize_remote_target(optional_string(arguments.get("target"))),
            "task_path": remote_paths[0] if remote_paths else None,
            "remote_paths": remote_paths,
            "resources": dict(arguments.get("resources") or {}),
        }
    if mode in {ExecutionMode.ASSIST, ExecutionMode.REPRODUCIBLE}:
        assist_check = _validate_assist_remote_score_request(
            arguments=arguments,
            tool_id=tool_id,
            side_effect_level=side_effect_level,
            project_authorized=project_record_args is not None,
        )
        if assist_check:
            assist_check.update(
                {
                    "command_preview": guarded_command,
                    "selection": selection,
                    "evidence_boundary": EVIDENCE_BOUNDARY,
                    "can_promote_to_success": False,
                }
            )
            return assist_check
    if arguments.get("dry_run"):
        return {
            "status": "dry_run",
            "tool_id": tool_id,
            "target": normalize_remote_target(optional_string(arguments.get("target"))),
            "command_preview": guarded_command,
            "timeout_seconds": timeout_seconds,
            "side_effect_level": side_effect_level,
            "remote_execution": None,
            "selection": selection,
            "evidence_boundary": EVIDENCE_BOUNDARY,
            "can_promote_to_success": False,
        }
    block = _mlip_authorization_block(
        arguments, action=tool_id, side_effect_level=side_effect_level, remote_paths=remote_paths
    )
    if block:
        block["command_preview"] = guarded_command
        block["target"] = normalize_remote_target(optional_string(arguments.get("target")))
        block["selection"] = selection
        return block
    if project_record_args is not None:
        started = record_project_execution(
            {**project_record_args, "event": "started", "status": "started"}
        )
        if started.get("status") != "ok":
            return {
                "status": "BLOCK",
                "failure_class": "authorization_required",
                "blockers": list(started.get("blockers") or ["project_lease_required"]),
                "authorization": started,
                "tool_id": tool_id,
                "side_effect_level": side_effect_level,
                "command_preview": guarded_command,
                "selection": selection,
                "evidence_boundary": EVIDENCE_BOUNDARY,
                "can_promote_to_success": False,
            }
    result = run_remote_process(
        target=optional_string(arguments.get("target")),
        remote_command=guarded_command,
        timeout_seconds=timeout_seconds,
        tool_id=tool_id,
        side_effect_level=side_effect_level,
    )
    wrapped = _wrap_remote_result(result, selection)
    if tool_id == "mlip_submit_batch" and result.get("status") == "completed":
        # The synchronous runner has no scheduler ID. Bind controlled submit to
        # this execution, never to a caller-supplied lifecycle reference.
        wrapped["run_id"] = (
            project_record_args["run_id"] if project_record_args is not None
            else f"mlip_submit_batch.{uuid.uuid4().hex}"
        )
    if project_record_args is not None:
        status = str(result.get("status") or "failed")
        wrapped["execution_record"] = record_project_execution(
            {
                **project_record_args,
                "event": "completed" if status == "completed" else "failed",
                "status": status,
                "result_summary": status,
            }
        )
    return wrapped


def _validate_assist_remote_score_request(
    *,
    arguments: JsonDict,
    tool_id: str,
    side_effect_level: str,
    project_authorized: bool = False,
) -> JsonDict | None:
    # Read-only remote operations (runtime probe, scoring) are project inspection,
    # not research-governed work; only the target scope is checked here.
    if side_effect_level == "P3_remote_read":
        allowed_target_error = _validate_assist_remote_target(arguments)
        return allowed_target_error
    if (
        tool_id == "mlip_submit_batch"
        and side_effect_level == "P4_remote_file_write"
        and project_authorized
    ):
        return _validate_assist_remote_target(arguments)
    if tool_id == "mlip_relax_short" and side_effect_level == "P4_remote_file_write":
        allowed_target_error = _validate_assist_remote_target(arguments)
        if allowed_target_error:
            return allowed_target_error
        output = optional_string(arguments.get("output"))
        structure = optional_string(arguments.get("structure"))
        if not output:
            return {
                "status": "BLOCK",
                "failure_class": "mlip_relax_output_required",
                "blockers": ["remote_output_path_required"],
                "tool_id": tool_id,
                "side_effect_level": side_effect_level,
            }
        if structure and posixpath.normpath(structure) == posixpath.normpath(output):
            return {
                "status": "BLOCK",
                "failure_class": "mlip_relax_output_must_differ_from_input",
                "blockers": ["remote_output_must_not_overwrite_input"],
                "tool_id": tool_id,
                "side_effect_level": side_effect_level,
            }
        steps = arguments.get("steps")
        if steps is not None and (
            isinstance(steps, bool) or not isinstance(steps, int) or not 0 <= steps <= 20
        ):
            return {
                "status": "BLOCK",
                "failure_class": "mlip_relax_steps_exceed_assist_limit",
                "blockers": ["assist_relax_steps_must_be_between_0_and_20"],
                "tool_id": tool_id,
                "side_effect_level": side_effect_level,
                "max_steps": 20,
            }
        return None
    return {
        "status": "BLOCK",
        "failure_class": "controlled_mode_required",
        "blockers": ["execution_mode_requires_controlled"],
        "tool_id": tool_id,
        "side_effect_level": side_effect_level,
    }


def _validate_assist_remote_target(arguments: JsonDict) -> JsonDict | None:
    requested_target = optional_string(arguments.get("target"))
    try:
        normalized_target = normalize_remote_target(requested_target)
    except ValueError:
        return {
            "status": "BLOCK",
            "failure_class": "remote_target_not_configured",
            "blockers": ["explicit_remote_target_required"],
        }
    # Allowed: the configured default/profile target, or a Host declared in ~/.ssh/config.
    allowed_targets = set(declared_ssh_hosts())
    for candidate in (REMOTE_DEFAULT_TARGET, REMOTE_PROFILE_ID):
        if optional_string(candidate):
            with contextlib.suppress(ValueError):
                allowed_targets.add(normalize_remote_target(candidate))
    if normalized_target not in allowed_targets:
        return {
            "status": "BLOCK",
            "failure_class": "remote_target_not_allowed_for_assist",
            "blockers": ["assist_remote_target_not_allowed"],
            "target": normalized_target,
            "allowed_targets": sorted(allowed_targets),
        }
    return None


def _wrap_remote_result(result: JsonDict, selection: JsonDict | None) -> JsonDict:
    parsed = _parse_remote_json_result(result)
    status = "ok" if result.get("status") == "completed" else "failed"
    if status == "ok":
        if not parsed or parsed.get("status") in ("failed", "error", "blocked", "BLOCK"):
            status = "failed"
        elif parsed.get("status") in ("partial", "partial_failed"):
            status = "partial"
    return {
        "status": status,
        "remote_execution": result,
        "selection": selection,
        "result": parsed,
        "evidence_boundary": EVIDENCE_BOUNDARY,
        "can_promote_to_success": False,
    }


def _mlip_requested_paths(arguments: JsonDict) -> list[str]:
    values = []
    for key in ("structure", "output", "manifest_path"):
        value = optional_string(arguments.get(key))
        if value:
            values.append(value)
    values.extend(str(item) for item in arguments.get("structures") or [])
    return list(dict.fromkeys(values))


def _validate_mlip_paths(paths: list[str]) -> JsonDict | None:
    root = posixpath.normpath(REMOTE_MLIP_ROOT)
    for value in paths:
        if (
            "\\" in value
            or not value.startswith("/")
            or any(part in {".", ".."} for part in value.split("/"))
        ):
            return {
                "status": "BLOCK",
                "failure_class": "remote_path_invalid",
                "blockers": ["remote_path_must_be_absolute_posix"],
                "remote_path": value,
            }
        resolved = posixpath.normpath(value)
        if not (resolved == root or resolved.startswith(root + "/")):
            return {
                "status": "BLOCK",
                "failure_class": "remote_path_out_of_scope",
                "blockers": ["remote_path_outside_controlled_mlip_root"],
                "remote_path": value,
                "controlled_root": root,
            }
    return None


def _parse_remote_json_result(result: JsonDict) -> JsonDict | None:
    stdout = str(result.get("stdout") or "").strip()
    if not stdout:
        return None
    # Deployed tools print a final one-line receipt after any progress lines.
    # Never fall back to a successful preparation line when the runner failed.
    try:
        return parse_json_record(stdout)
    except (ValueError, RecursionError):
        if "\n" not in stdout:
            return None
        try:
            return parse_json_record(stdout.rsplit("\n", 1)[1])
        except (ValueError, RecursionError):
            return None
