"""VASP tool and schema declarations with explicitly supplied handlers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from chem_mcp_shared import JsonDict, ToolSpec, object_schema
from vasp_run_inspection import trajectory_bonds_schema

from servers.adsorption_policy_schema import adsorption_policy_schema_properties
from servers.parser_checkpoint_inspection import parser_checkpoint_inspection_tool
from servers.vasp_electrochemistry_tools import tools as vasp_electrochemistry_tools
from servers.vasp_force_identity import recovery_frame_schema
from servers.vasp_input_publication import tools as vasp_input_publication_tools
from servers.vasp_modeling_tools import vasp_modeling_tools
from servers.vasp_submission_archive import tools as vasp_submission_archive_tools
from servers.vasp_submission_materialization import tools as vasp_submission_materialization_tools
from servers.vasp_submission_outputs import tools as vasp_submission_output_tools


def _potcar_labels_schema() -> JsonDict:
    return {
        "type": "array", "items": {"type": "string", "minLength": 1}, "minItems": 1,
        "description": "Pass atom_mapping.potcar_labels from structure_convert_with_ase. "
                       "One exact TITEL label per POSCAR species block, including repeated elements. "
                       "Requires complete POTCAR datasets; not an element mapping or a file hash.",
    }


def _expected_moments_schema() -> JsonDict:
    return {
        "type": "array", "items": {"type": "number"}, "minItems": 1,
        "description": "Selected candidate moments_mu_b in POSCAR order. Check collinear ISPIN=2 and the initial MAGMOM values, not final magnetization.",
    }


def _step_forecast_schema() -> JsonDict:
    parent = {"type": "string", "minLength": 1, "pattern": r"\S",
              "description": "Use the same parent ID for restarts, rotations and atom reorderings of one start."}
    sample = object_schema({
        "sibling": {"type": "string", "minLength": 1, "pattern": r"^[^/\\:]+$",
                    "description": "Name of an adjacent local run directory, not a path."},
        "parent_id": parent,
        "outcar_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
    }, required=["sibling", "parent_id", "outcar_sha256"])
    history = {"type": "array", "minItems": 1, "maxItems": 64, "items": sample}
    return object_schema({
        "parent_id": parent,
        "coverage": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1},
        "calibration": history,
        "validation": history,
    }, required=["parent_id", "coverage", "calibration", "validation"])


def _supercell_matrix() -> JsonDict:
    return {
        "type": "array", "minItems": 3, "maxItems": 3,
        "items": {
            "type": "array", "minItems": 3, "maxItems": 3,
            "items": {"type": "integer", "minimum": -16, "maximum": 16},
        },
        "description": "Integer rows acting on the parent lattice. Supply parent periodic flags. "
                       "Local only, up to 4096 atoms after expansion. Partial direct-axis constraints must have an exact representation in the new lattice.",
    }


def _periodic_boundary_schema() -> JsonDict:
    return {
        "type": "array",
        "items": {"type": "boolean"},
        "minItems": 3,
        "maxItems": 3,
        "description": "Physical periodicity along lattice vectors a,b,c. False requires one unshifted point. POSCAR alone does not declare this.",
    }


def vasp_structure_selection_properties() -> JsonDict:
    """VASP-only source binding shared by both recommendation entry points."""
    return {
        "candidate_batch": {
            "type": "object",
            "description": (
                "Local adsorption: with candidate_manifest_path instead of structure_path, "
                "preflight all adjacent builder POSCARs. Only passing rows get read-only "
                "preview parameters. Distances are in angstrom. No energy or activity rank."
            ),
            "properties": {
                "min_adsorbate_height": {"type": "number"},
                "min_adsorbate_slab_distance": {"type": "number", "minimum": 0},
                "min_lateral_image_distance": {"type": "number", "minimum": 0},
                "min_vacuum_thickness": {"type": "number", "minimum": 0},
                "adsorption": {
                    "type": "object", "additionalProperties": False, "required": ["ranges"],
                    "description": (
                        "Reuse initial structure_adsorption_batch_preflight element-pair ranges "
                        "(distance / sum of covalent radii, not angstrom). Omission runs only "
                        "the baseline screen. symprec_A may accompany ranges but does not filter "
                        "candidates. Do not transfer endpoint or per-row contact assignments."
                    ),
                    "properties": {
                        "ranges": {
                            "type": "object", "minProperties": 1,
                            "additionalProperties": {
                                "type": "array", "minItems": 2, "maxItems": 2,
                                "items": {"type": "number", "minimum": 0},
                            },
                        },
                        "symprec_A": {"type": "number", "exclusiveMinimum": 0},
                    },
                },
                "adsorbate_source_bond_pairs": {
                    "type": "array",
                    "description": (
                        "Optional zero-based bonds in source adsorbate order, not POSCAR rows. "
                        "Use [] for a single atom. Omit to use declared bonds from the builder. "
                        "When adsorption.ranges are supplied, listed bonds must match them for preview."
                    ),
                    "items": {
                        "type": "array", "minItems": 2, "maxItems": 2,
                        "items": {"type": "integer", "minimum": 0},
                    },
                },
            },
            "additionalProperties": False,
        },
        "candidate_manifest_path": {
            "type": "string", "minLength": 1,
            "description": (
                "Local adsorption only. Use structure_build_adsorption_sites manifest_path "
                "and either structure_path (relative to workdir or absolute) or candidate_batch, confirm "
                "periodic_boundary_flags=[true,true,false]. Derive the atom groups from "
                "the verified POSCAR map. Preserves the builder's constraints, including "
                "fully mobile inputs; omit manual indices, fixed_layer_count and modeling_candidate."
            ),
        },
        "modeling_candidate": {
            "type": "object",
            "description": (
                "Neutral vacancy or substitution: pass an unchanged candidate from vasp_modeling_defect_candidates "
                "for relax or static. Host site_index is zero-based; a vacancy no longer occupies a POSCAR row. "
                "Local supercell: pass candidates[0] from vasp_modeling_supercell for relax, static or phonon; "
                "the resulting lattice periodicity is already mapped. "
                "Local slab or adsorption: pass one unchanged candidates[i] from "
                "vasp_modeling_slab_candidates or vasp_modeling_adsorbate_candidates instead "
                "of structure_path. Use task_family=slab for an explicit zero-coverage substrate-only "
                "control and adsorption for occupied candidates. Confirm periodic_boundary_flags=[true,true,false] for a "
                "slab simulated in a three-periodic cell. Returns inline POSCAR preview."
            ),
            "required": ["structure", "candidate_id", "operation", "output_sha256"],
        },
        "expected_structure_sha256": {
            "type": "string", "pattern": "^[0-9a-f]{64}$",
            "description": "Require the reviewed source bytes, e.g. from a relaxation static_recommendation.",
        },
    }


def _adsorption_batch_schema() -> JsonDict:
    return {
        "type": "object", "additionalProperties": False,
        "description": (
            "Local only. Reuse batch_preview_parameters from the VASP adsorption recommendation. "
            "Select passing rows by their original manifest indices. Supply project_root and a new "
            "workdir under it. Use one parameter_reasons map and explicit potcar_path or defer_potcar."
        ),
        "required": ["candidate_manifest_path", "candidate_manifest_sha256", "settings", "manifest_indices"],
        "properties": {
            "candidate_manifest_path": {"type": "string", "minLength": 1},
            "candidate_manifest_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
            "manifest_indices": {
                "type": "array", "minItems": 1, "maxItems": 3, "uniqueItems": True,
                "items": {"type": "integer", "minimum": 0},
            },
            "settings": {
                "type": "object", "additionalProperties": False,
                "required": ["candidate_batch", "periodic_boundary_flags"],
                "properties": {
                    **periodic_sampling_properties(),
                    "candidate_batch": vasp_structure_selection_properties()["candidate_batch"],
                    "method_profile": {"type": "string"},
                    "system_type": {"type": "string"},
                },
            },
        },
    }


def _line_sampling_properties() -> JsonDict:
    return {
        "line_path": {
            "type": "array", "items": {"type": "string"},
            "description": "能带路径。Reviewed reciprocal endpoint pairs: label then three coordinates per row. "
            "Supply periodic_boundary_flags for a band recommendation preview.",
        },
        "points_per_segment": {"type": "integer"},
    }


def periodic_sampling_properties() -> JsonDict:
    return {
        "periodic_boundary_flags": _periodic_boundary_schema(),
        "maximum_reciprocal_spacing_inv_angstrom": {
            "oneOf": [
                {"type": "number", "exclusiveMinimum": 0},
                {"type": "array", "minItems": 3, "maxItems": 3,
                 "items": {"type": ["number", "null"], "exclusiveMinimum": 0}},
            ],
            "description": "Periodic spacing in inverse angstrom including 2*pi. Scalar or [a,b,c] limits with null on vacuum axes.",
        },
    }


def _magnetic_axis_review_schema() -> JsonDict:
    return {
        "type": "object", "additionalProperties": False,
        "description": "Compare same-method TOTEN by distinct SAXIS after checking final projected spinor moments.",
        "properties": {
            "minimum_moment_mu_b": {"type": "number", "exclusiveMinimum": 0},
            "maximum_axis_deviation_deg": {"type": "number", "exclusiveMinimum": 0, "maximum": 45},
            "maximum_relative_moment_difference": {"type": "number", "minimum": 0, "maximum": 1},
        },
        "required": ["minimum_moment_mu_b", "maximum_axis_deviation_deg", "maximum_relative_moment_difference"],
    }


def _surface_phase_schema() -> JsonDict:
    refs = {name: {"type": "string", "minLength": 1}
            for name in ("reference_ref", "method_ref", "solvent_ref", "surface_ref")}
    point = {"potential_v": {"type": "number"}, "ph": {"type": "number"}}
    scale = {"enum": ["SHE", "RHE"]}
    temperature = {"type": "number", "exclusiveMinimum": 0}
    bounds = {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "number"}}
    baseline = {**refs, **point, "potential_scale": scale, "temperature_k": temperature}
    phase = {
        **refs, "temperature_k": temperature, "id": {"type": "string", "minLength": 1},
        "source_ref": {"type": "string", "minLength": 1}, "energy_model": {"const": "fixed_charge_che"},
        "reference_surface_free_energy_ev": {"type": "number"},
        "exposed_area_angstrom2": {"type": "number", "exclusiveMinimum": 0},
        "electrons_consumed": {"type": "integer"}, "protons_consumed": {"type": "integer"},
    }
    return object_schema({
        "baseline": object_schema(baseline, required=list(baseline)),
        "potential_scale": scale, "potential_bounds_v": bounds, "ph_bounds": bounds,
        "tie_tolerance_ev_per_angstrom2": {"type": "number", "minimum": 0},
        "phases": {"type": "array", "minItems": 2, "maxItems": 32,
                   "items": object_schema(phase, required=list(phase))},
        "conditions": {"type": "array", "maxItems": 128, "items": object_schema(point, required=list(point))},
        "potential_series_ph": {
            "type": "number",
            "description": "按给定 pH 导出电位-表面自由能 CSV 和可编辑图。Select at least two distinct "
                           "in-bounds potentials from conditions at this pH. No extra grid is generated.",
        },
    }, required=["baseline", "potential_scale", "potential_bounds_v", "ph_bounds",
                 "tie_tolerance_ev_per_angstrom2", "phases"])


def vasp_submit_chain_schema_properties(_handlers: dict[str, Any]) -> JsonDict:
    return {
        **adsorption_policy_schema_properties(),
        "structure_package_ref": {"type": "string"},
        "source_artifact_ref": {"type": "string"},
        "canonical_object_ref": {"type": "string"},
        "conversion_receipt_ref": {"type": "string"},
        "lineage_ref": {"type": "string"},
        "task_family_structure_gate_ref": {"type": "string"},
        "task_family_structure_gate_status": {"type": "string"},
        "structure_package_summary": {"type": "object"},
        "research_decision_package_ref": {"type": "string"},
        "method_decision_ref": {"type": "string"},
        "modeling_decision_ref": {"type": "string"},
        "parameter_decision_set_ref": {"type": "string"},
        "manual_reproduction_mode": {"type": "boolean"},
        "manual_parameter_source_ref": {"type": "string"},
        "manual_user_parameter_ref": {"type": "string"},
        "manual_reproduction_qualification_ceiling": {"type": "string"},
        "manual_reproduction_forbid_auto_upgrade": {"type": "boolean"},
        "manual_reproduction_contract": {"type": "object"},
        "parameter_reasons": {
            "type": "object",
            "additionalProperties": {"type": "string", "minLength": 1},
        },
        "adsorbate_indices": {
            "type": "array",
            "items": {"type": "integer", "minimum": 0},
            "minItems": 1,
            "uniqueItems": True,
        },
        "slab_indices": {
            "type": "array",
            "items": {"type": "integer", "minimum": 0},
            "minItems": 1,
            "uniqueItems": True,
        },
        "fixed_layer_indices": {
            "type": "array",
            "items": {"type": "integer", "minimum": 0},
            "minItems": 1,
            "uniqueItems": True,
        },
        "selective_dynamics_policy": {"type": "object"},
        "require_selective_dynamics": {"type": "boolean"},
        "min_adsorbate_height": {"type": "number", "exclusiveMinimum": 0},
        "min_adsorbate_slab_distance": {"type": "number", "exclusiveMinimum": 0},
        "min_lateral_image_distance": {"type": "number", "exclusiveMinimum": 0},
        "min_vacuum_thickness": {"type": "number", "exclusiveMinimum": 0},
        "input_bundle_ref": {"type": "string"},
        "input_bundle_manifest_ref": {"type": "string"},
        "input_bundle_gate_ref": {"type": "string"},
        "input_bundle_gate_status": {"type": "string"},
        "final_input_materialization_preflight_ref": {"type": "string"},
        "materialization_authorization_preview_ref": {"type": "string"},
        "input_bundle_summary": {"type": "object"},
    }


def vasp_submission_locator_schema_properties(_handlers: dict[str, Any]) -> JsonDict:
    return {
        "request_id": {"type": "string", "minLength": 1},
        "submission_locator": {"type": "string", "minLength": 1},
        "submission_ref": object_schema(
            {
                "ref_id": {"type": "string", "minLength": 1},
                "ref_type": {"type": "string", "minLength": 1},
            },
            required=["ref_id", "ref_type"],
        ),
    }


def vasp_neb_parser_schema_properties(_handlers: dict[str, Any]) -> JsonDict:
    return {
        "workdir": {"type": "string"},
        "remote_workdir": {"type": "string"},
        "remote_root": {
            "type": "string", "minLength": 1,
            "description": "Absolute project root for a bounded remote snapshot on this target.",
        },
        "backend": {"type": "string", "enum": ["local", "remote"]},
        "target": {"type": "string"},
        "fixture_stdout": {"type": "string"},
        "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300},
    }


def tools(_handlers: dict[str, Any]) -> list[ToolSpec]:
    return [
        *specialized_tools(_handlers),
        *readiness_and_summary_tools(_handlers),
        *neb_tools(_handlers),
        *family_gate_tools(_handlers),
        *output_tools(_handlers),
        *settings_and_input_tools(_handlers),
        *execution_tools(_handlers),
    ]


def specialized_tools(_handlers) -> list[ToolSpec]:
    return [
        *vasp_input_publication_tools(),
        *vasp_electrochemistry_tools(),
        *vasp_modeling_tools(),
        *vasp_submission_output_tools(),
        parser_checkpoint_inspection_tool(
            name="vasp_submission_inspect_parser_checkpoint",
            expected_schema_version="chem.compute.vasp-submission-parser-checkpoint.v2",
            description=(
                "Inspect a caller-retained VASP materialized parser checkpoint entirely in memory. "
                "Accept only the checkpoint envelope; do not provide project, path, database, "
                "evidence, submission or source locator fields. This validates integrity only "
                "and does not authenticate source issuance, reread files, reparse or qualify science."
            ),
        ),
        *vasp_submission_archive_tools(),
        *vasp_submission_materialization_tools(),
    ]


def readiness_and_summary_tools(_handlers) -> list[ToolSpec]:
    return [
        ToolSpec(
            name="vasp_profile",
            description="Return the configured default target and matching historical VASP hints. No live probe.",
            input_schema=object_schema({}),
            handler=_handlers["vasp_profile"],
        ),
        ToolSpec(
            name="vasp_rule_catalog",
            description="Return the 26-section VASP task-readiness and acceptance rule catalog.",
            input_schema=object_schema({}),
            handler=_handlers["vasp_rule_catalog"],
        ),
        ToolSpec(
            name="vasp_task_readiness_audit",
            description="Audit a VASP task directory against the 26-section checklist. Use the requested task_family, then metadata, then ordinary static or relaxation INCAR tags. Return task_family_source. Preflight omits future job IDs and reports POTCAR handling separately in handling_notices.",
            input_schema=object_schema(
                {
                    "workdir": {"type": "string"},
                    "task_family": {"type": "string"},
                    "periodic_boundary_flags": {
                        **_periodic_boundary_schema(),
                        "description": "For local band readback: check candidate KPOINTS reciprocal pairs "
                        "against declared periodic axes a, b, c. Not inferred from POSCAR.",
                    },
                    "stage": {"type": "string"},
                    "runbook": {"type": "string"},
                    "metadata_path": {"type": "string"},
                    "site_spec": {"type": "object"},
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "remote_root": {"type": "string"},
                    "remote_fixture_mode": {"type": "string"},
                    "remote_max_file_bytes": {"type": "integer", "minimum": 1024},
                },
                required=["workdir"],
            ),
            handler=_handlers["vasp_task_readiness_audit"],
        ),
        ToolSpec(
            name="vasp_validate_input_set",
            description="Validate VASP inputs in one read. Return explicit INCAR controls, mesh and shift, constraint counts, redacted potential metadata, file hashes and strict POSCAR diagnostics.",
            input_schema=object_schema(
                {
                    "workdir": {"type": "string"},
                    "compact": {"type": "boolean", "default": True, "description": "Omit per-atom POSCAR arrays after validation. Set false for full arrays."},
                    "expected_poscar_sha256": {
                        "type": "string", "pattern": "^[0-9a-f]{64}$",
                        "description": "Match the published POSCAR to structure_identity.planned_sha256 before assigning the selected moments to sites.",
                    },
                    "periodic_boundary_flags": _periodic_boundary_schema(),
                    "expected_collinear_moments_mu_b": _expected_moments_schema(),
                    "require_kspacing": {
                        "type": "boolean",
                        "description": "Local only: require explicit INCAR KSPACING and absent KPOINTS. Mesh is a prediction.",
                    },
                    "expected_kpoints": {
                        "type": "object",
                        "description": "Verify an automatic Gamma or Monkhorst mesh, centering and shift using the same expectation as vasp_input_bundle_compile.",
                    },
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "remote_root": {"type": "string"},
                    "remote_fixture_mode": {"type": "string"},
                    "remote_max_file_bytes": {"type": "integer"},
                    "task_family": {"type": "string"},
                    "potential_family": {"type": "string"},
                    "potential_mapping": {
                        "type": "object",
                        "additionalProperties": {"type": "string"},
                    },
                    "selective_dynamics_policy": {
                        "type": "object",
                        "description": "Compare POSCAR T/F markers against explicit role groups and the selected VASPKIT policy.",
                    },
                    "expected_manifest": {"type": "object"},
                },
                required=["workdir"],
            ),
            handler=_handlers["vasp_validate_input_set"],
        ),
        ToolSpec(
            name="vasp_parse_oszicar",
            description="Parse VASP OSZICAR ionic energy summary.",
            input_schema=object_schema(
                {
                    "path": {"type": "string"},
                    "incremental": {
                        "type": "boolean",
                        "description": "Local monitoring only. Resume complete lines, sample the prefix on growth, retain 12 recent steps. Omit for full electronic history.",
                    },
                    "if_observation_version": {
                        "type": "string", "pattern": "^[a-f0-9]{64}$",
                        "description": "For incremental reads, return change metadata only when this version is current.",
                    },
                    "persistent_cursor": {"type": "boolean", "description": "Reuse the incremental cursor under CHEM_COMPUTE_EVIDENCE_ROOT across local processes."},
                    "prefix_verification": {"enum": ["sampled", "full", "append_only"], "description": "On growth, sample or hash the prior parsed prefix. append_only uses filesystem append-only protection on a trusted local writer."},
                    "changes_only": {"type": "boolean", "description": "Return only the version and status for unchanged complete observations."},
                    "parse_timeout_seconds": {"type": "number", "exclusiveMinimum": 0, "maximum": 300, "description": "Optional per-item deadline checked between local incremental read chunks."},
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "remote_root": {"type": "string", "minLength": 1},
                    "remote_fixture_mode": {"type": "string"},
                    "remote_max_file_bytes": {"type": "integer", "minimum": 1024},
                },
                required=["path"],
            ),
            handler=_handlers["vasp_parse_oszicar"],
        ),
        ToolSpec(
            name="vasp_parse_outcar_summary",
            description=(
                "Parse a bounded VASP OUTCAR completion and error summary. In force_history, "
                "step counts complete force blocks and ionic_iteration is the reported ionic "
                "step, omitted when unknown. Join SCF observations by ionic iteration within a run."
            ),
            input_schema={
                **object_schema(
                {
                    "path": {"type": "string"},
                    "incremental": {
                        "type": "boolean",
                        "description": "Local monitoring only. Resume complete lines, sample the prefix on growth, retain 12 recent steps. Omit for a complete SHA-256 scan.",
                    },
                    "if_observation_version": {
                        "type": "string", "pattern": "^[a-f0-9]{64}$",
                        "description": "For incremental reads, return change metadata only when this version is current.",
                    },
                    "persistent_cursor": {"type": "boolean", "description": "Reuse the incremental cursor under CHEM_COMPUTE_EVIDENCE_ROOT across local processes."},
                    "prefix_verification": {"enum": ["sampled", "full", "append_only"], "description": "On growth, sample or hash the prior parsed prefix. append_only uses filesystem append-only protection on a trusted local writer."},
                    "changes_only": {"type": "boolean", "description": "Return only the version and status for unchanged complete observations."},
                    "parse_timeout_seconds": {"type": "number", "exclusiveMinimum": 0, "maximum": 300, "description": "Optional per-item deadline checked between local incremental read chunks."},
                    "max_bytes": {"type": "integer"},
                    "observation_page": {
                        "type": "object", "additionalProperties": False,
                        "oneOf": [{"required": ["entries"]}, {"required": ["page_ref"]}],
                        "description": "Inspect a local ordered list or resume a retained single page with persistent_cursor=true.",
                        "properties": {
                            "entries": {
                                "type": "array", "minItems": 1, "maxItems": 2000,
                                "items": {
                                    "type": "object", "additionalProperties": False, "required": ["id", "path"],
                                    "properties": {
                                        "id": {"type": "string", "minLength": 1, "maxLength": 256},
                                        "path": {"type": "string", "minLength": 1, "maxLength": 4096},
                                        "if_observation_version": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
                                    },
                                },
                            },
                            "offset": {"type": "integer", "minimum": 0},
                            "limit": {"type": "integer", "minimum": 1, "maximum": 500},
                            "workers": {"type": "integer", "minimum": 1, "maximum": 4},
                            "page_token": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
                            "retain": {"type": "boolean", "description": "Save one page in the private evidence root and return a page_ref. Up to 500 entries, offset zero."},
                            "page_ref": {"type": "string", "pattern": "^[a-f0-9]{64}$",
                                         "description": "Poll a saved page without resending entries. Reuse the original parser options."},
                            "edit_entries": {
                                "type": "object", "minProperties": 1, "additionalProperties": False,
                                "description": "With page_ref, remove existing IDs and add or replace paths. Unchanged IDs keep their observations.",
                                "properties": {
                                    "remove_ids": {"type": "array", "minItems": 1, "maxItems": 500, "uniqueItems": True,
                                                   "items": {"type": "string", "minLength": 1, "maxLength": 256}},
                                    "upsert_entries": {"type": "array", "minItems": 1, "maxItems": 500,
                                                       "items": object_schema({
                                                           "id": {"type": "string", "minLength": 1, "maxLength": 256},
                                                           "path": {"type": "string", "minLength": 1, "maxLength": 4096},
                                                       }, required=["id", "path"])},
                                },
                            },
                        },
                    },
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "remote_root": {"type": "string", "minLength": 1},
                    "remote_fixture_mode": {"type": "string"},
                    "remote_max_file_bytes": {"type": "integer", "minimum": 1024},
                },
                ),
                "oneOf": [
                    {"required": ["path"]},
                    {"required": ["observation_page", "incremental"], "properties": {"incremental": {"const": True}}},
                ],
            },
            handler=_handlers["vasp_parse_outcar_summary"],
        ),
        ToolSpec(
            name="vasp_parse_vasprun",
            description="Parse a bounded vasprun.xml summary using lightweight XML inspection.",
            input_schema=object_schema(
                {
                    "path": {"type": "string"},
                    "max_bytes": {"type": "integer"},
                    "ionic_steps": {
                        "type": "array", "maxItems": 20, "uniqueItems": True,
                        "items": {"type": "integer", "minimum": 1},
                        "description": "Read final ionic frame and these one-based closed calculation elements. Use [] for final frame, DFPT dielectric tensors and Fermi-Dirac smearing evidence where available.",
                    },
                    "compare_local_outputs": {
                        "type": "boolean",
                        "description": "Cross-check the final XML frame against sibling OUTCAR, OSZICAR, POSCAR and CONTCAR. Local only.",
                    },
                    "force_groups": {
                        "type": "object", "maxProperties": 16, "minProperties": 1,
                        "additionalProperties": {
                            "type": "array", "minItems": 1, "maxItems": 10000, "uniqueItems": True,
                            "items": {"type": "integer", "minimum": 1},
                        },
                        "description": "Named groups of one-based atom indices for final active-force review. Requires compare_local_outputs.",
                    },
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "remote_root": {"type": "string", "minLength": 1},
                    "remote_fixture_mode": {"type": "string"},
                    "remote_max_file_bytes": {"type": "integer", "minimum": 1024},
                },
                required=["path"],
            ),
            handler=_handlers["vasp_parse_vasprun"],
        ),
        ToolSpec(
            name="vasp_diagnose_convergence",
            description=(
                "Classify VASP convergence or runtime failure from output files, including "
                "force, energy, and timing trends. The force window restarts at a new run, "
                "a change of observed optimizer settings or a gap in ionic steps. "
                "With adsorbate_indices_1based, substrate_motion separates mean substrate translation "
                "from internal motion and relative adsorbate displacement. Inspect adsorbate_nearest_other "
                "per frame (3D minimum image, not a bond). Recent oscillation warrants review only."
            ),
            input_schema=object_schema(
                {
                    "workdir": {"type": "string"},
                    "task_type": {"type": "string"},
                    "incar_text": {"type": "string", "maxLength": 1000000},
                    "oszicar": {"type": "string"},
                    "bonds": trajectory_bonds_schema(),
                    "include_force_reference": {
                        "type": "boolean", "default": False,
                        "description": "Return verified first-step raw forces and separately the last SCF-converged review geometry if available.",
                    },
                    "adsorbate_indices_1based": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 1},
                        "uniqueItems": True,
                    },
                    "poscar": {
                        "type": "string",
                        "description": "Explicit original POSCAR for atom ordering and constraints when collected outputs are stored separately.",
                    },
                    "surface_normal": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                        "description": "Outward Cartesian normal, normalized for the raw adsorbate force projection.",
                    },
                    "outcar": {"type": "string"},
                    "vasp_err": {"type": "string"},
                    "contcar": {"type": "string"},
                    "runbook": {"type": "string"},
                }
            ),
            handler=_handlers["vasp_diagnose_convergence"],
        ),
        ToolSpec(
            name="vasp_acceptance_check",
            description="Run an end-to-end VASP task acceptance check over inputs, outputs, stderr, CONTCAR, and optional runbook text.",
            input_schema=object_schema(
                {
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "workdir": {"type": "string"},
                    "task_type": {"type": "string"},
                    "runbook": {"type": "string"},
                    "require_contcar": {"type": "boolean"},
                    "remote_root": {"type": "string"},
                    "max_err_bytes": {"type": "integer"},
                    "expected_frequency_modes": {"type": "integer", "minimum": 1},
                    "allowed_imaginary_mode_count": {"type": "integer", "minimum": 0},
                    "imaginary_mode_tolerance_cm1": {"type": "number", "minimum": 0},
                    "remote_fixture_mode": {"type": "string"},
                    "remote_max_file_bytes": {"type": "integer"},
                },
                required=["workdir"],
            ),
            handler=_handlers["vasp_acceptance_check"],
        ),
        ToolSpec(
            name="vasp_task_family_check",
            description="POSCAR 收敛测试: 截断能 ENCUT、K点网格批量静态输入预览 (convergence)。VASP preflight or acceptance evidence including cell_relax, ci_neb, dimer, frequency, ts_frequency, aimd, dft_u, hse, optics, wannier90, gw, bse and interfaces. Frequency acceptance requires expected_frequency_modes. Supply temperature_k for harmonic corrections.",
            input_schema=object_schema(
                {
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "workdir": {"type": "string"},
                    "task_family": {"type": "string"},
                    "mode": {"type": "string"},
                    "saddle_review": {
                        "type": "object", "additionalProperties": False,
                        "description": "Indexed Cartesian path and vib/OUTCAR at the saddle. Dimer uses initial/ and final/ endpoints. Same atom order required.",
                        "properties": {
                            "min_overlap": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
                            "force_limit_ev_ang": {"type": "number", "exclusiveMinimum": 0},
                            "project_tasks": {
                                "type": "object", "additionalProperties": False,
                                "description": "Local NEB acceptance requires distinct current calculations from one project and expected_frequency_modes matching the mobile degrees of freedom. Supply both endpoint frequency tasks together with temperature_k for vibrational corrections, or omit all three. Check details.saddle.next_call for missing bindings.",
                                "properties": {name: {"type": "string", "minLength": 1} for name in (
                                    "path", "initial", "final", "transition_frequency", "initial_frequency", "final_frequency",
                                )},
                                "required": ["path", "initial", "final", "transition_frequency"],
                            },
                        },
                        "required": ["min_overlap", "force_limit_ev_ang"],
                    },
                    "reuse_observations": {"type":"boolean","description":"Reuse eligible local observations under CHEM_COMPUTE_EVIDENCE_ROOT. Complete NEB images and convergence points use pathname and filesystem identity with content hashes from their original reads. Other family caches rehash inputs."},
                    "interface_readback": {
                        "type": "object", "additionalProperties": False,
                        "description": "Read executed solvent, field and dipole settings from OUTCAR. For constant potential, compare raw final Fermi energy and echoed EFERMI_REF with the supplied eV tolerance.",
                        "properties": {"potential_tolerance_ev": {"type": "number", "exclusiveMinimum": 0}},
                    },
                    "workers": {"type":"integer","minimum":1,"maximum":4,"description":"Bound local series or convergence point parallelism. Defaults to serial."},
                    "compare_static": {
                        "type": "boolean",
                        "description": "Review static series at identical geometry and settings except MAGMOM seeds. Require matching electron counts and method echoes. With defect formation, compare distinct neutral vacancy sites from one parent; save each structure_build_defect result as defect.json beside its unchanged POSCAR.",
                    },
                    "method_readback": {
                        "type": "object", "minProperties": 1, "maxProperties": 40,
                        "additionalProperties": {"type": "string", "minLength": 1, "maxLength": 512},
                        "description": "Reviewed INCAR tag values. Compare the plan to collected INCAR in preflight and to executed OUTCAR echoes in acceptance.",
                    },
                    "compare_magnetic_axes": _magnetic_axis_review_schema(),
                    "surface_phase_diagram": {
                        **_surface_phase_schema(),
                        "description": "Compare declared fixed-charge CHE surface free energies with one reviewed reference and normalization. Return stable boundary segments and minima.",
                    },
                    "elastic_stress_series": {
                        "type": "object", "additionalProperties": False,
                        "description": "Local elastic_eos: preview or replay host and candidate-NNN "
                                       "static cells. Return clamped-ion stiffness and point residuals as CSV in GPa.",
                        "oneOf": [{"required": ["modeling_request"]}, {"required": ["plan_id"]}],
                        "properties": {
                            "plan_id": {
                                "type": "string", "pattern": r"^research-plan\.[A-Za-z0-9_-]{8,64}$",
                                "description": "With workdir=project root, replay the saved analyze receipt, not live files.",
                            },
                            "modeling_request": {
                                "type": "object", "description": "vasp_modeling_elastic_strains arguments.",
                            },
                            "point_keys": {
                                "type": "array", "minItems": 1, "maxItems": 32, "uniqueItems": True,
                                "items": {"type": "string", "pattern": "^(host|candidate-[0-9]{3})$"},
                                "description": "Preflight only: preview selected inputs in original order, no work submitted.",
                            },
                        },
                    },
                    "phonon_force_series": {
                        "type": "object", "additionalProperties": False,
                        "description": "Replay generated local static VASP displacements and analyze collected forces with phonopy.",
                        "required": ["modeling_request", "mesh", "temperatures_k", "imaginary_frequency_tolerance_cm1"],
                        "properties": {
                            "modeling_request": {"type": "object",
                                                 "description": "vasp_modeling_phonon_displacements arguments."},
                            "mesh": {"type": "array", "minItems": 3, "maxItems": 3,
                                     "items": {"type": "integer", "minimum": 1, "maximum": 128}},
                            "temperatures_k": {"type": "array", "minItems": 1, "maxItems": 128, "uniqueItems": True,
                                               "items": {"type": "number", "minimum": 0}},
                            "imaginary_frequency_tolerance_cm1": {"type": "number", "exclusiveMinimum": 0},
                            "convergence": object_schema({
                                "free_energy_tolerance_kj_per_mol": {"type": "number", "exclusiveMinimum": 0},
                                "electronic_spacing_tolerance_inv_angstrom": {"type": "number", "minimum": 0},
                                "points": {"type": "array", "minItems": 1, "maxItems": 6,
                                           "items": object_schema({
                                               "id": {"type": "string", "minLength": 1},
                                               "directory": {"type": "string", "minLength": 1},
                                               "supercell_matrix": {"type": "array", "minItems": 3, "maxItems": 3,
                                                                    "items": {"type": "array", "minItems": 3, "maxItems": 3,
                                                                              "items": {"type": "integer"}}},
                                               "mesh": {"type": "array", "minItems": 3, "maxItems": 3,
                                                        "items": {"type": "integer", "minimum": 1, "maximum": 128}},
                                           }, required=["id"])},
                            }, required=["free_energy_tolerance_kj_per_mol",
                                         "electronic_spacing_tolerance_inv_angstrom", "points"]),
                        },
                    },
                    "charge_scan": {
                        "type": "object", "additionalProperties": False,
                        "description": "Defect batch. Shared formation references, per-directory charge_state and optional correction_terms_ev/correction_evidence_refs. Chemical bounds [minimum,maximum] per species.",
                        "properties": {
                            "band_gap_ev": {"type": "number", "exclusiveMinimum": 0},
                            "band_edge_ref": {"type": "string", "minLength": 1},
                            "band_edge_evidence": {
                                "type": "object", "additionalProperties": False,
                                "description": "Compare the reported VBM and fundamental gap with a reviewed pristine EIGENVAL and the linked pristine OUTCAR digest.",
                                "properties": {
                                    "eigenval_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
                                    "pristine_outcar_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
                                    "occupancy_cutoff": {"type": "number", "exclusiveMinimum": 0, "maximum": 2},
                                    "tolerance_ev": {"type": "number", "exclusiveMinimum": 0},
                                },
                                "required": ["eigenval_sha256", "pristine_outcar_sha256", "occupancy_cutoff", "tolerance_ev"],
                            },
                            "dielectric_reference": {
                                "type": "object", "additionalProperties": False,
                                "description": "Check the dimensionless dielectric tensor declared for the external correction against a reviewed local DFPT XML.",
                                "properties": {
                                    "path": {"type": "string", "minLength": 1},
                                    "source_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
                                    "response": {"enum": ["ion_clamped", "electronic_plus_ionic"]},
                                    "tensor_used": {
                                        "type": "array", "minItems": 3, "maxItems": 3,
                                        "items": {"type": "array", "minItems": 3, "maxItems": 3,
                                                  "items": {"type": "number"}},
                                    },
                                    "absolute_tolerance": {"type": "number", "minimum": 0},
                                },
                                "required": ["path", "source_sha256", "response", "tensor_used", "absolute_tolerance"],
                            },
                            "finite_size_evidence": {
                                "type": "object", "additionalProperties": False,
                                "description": "Bind the finite-size correction model, dielectric response and observed supercell lengths to the charge series.",
                                "properties": {
                                    "correction_model": {"type": "string", "minLength": 1},
                                    "source_ref": {"type": "string", "minLength": 1},
                                    "dielectric_tensor": {"type": "array", "minItems": 3, "maxItems": 3,
                                                         "items": {"type": "array", "minItems": 3, "maxItems": 3,
                                                                   "items": {"type": "number"}}},
                                    "cell_lengths_angstrom": {"type": "array", "minItems": 3, "maxItems": 3,
                                                              "items": {"type": "number", "exclusiveMinimum": 0}},
                                    "potential_alignment": {
                                        "type": "object", "additionalProperties": False,
                                        "description": "Check an already listed q times delta_v_ev term for every charged state. Does not add a correction.",
                                        "required": ["reference_ref", "tolerance_ev", "states"],
                                        "properties": {
                                            "reference_ref": {"type": "string", "minLength": 1},
                                            "tolerance_ev": {"type": "number", "minimum": 0},
                                            "states": {"type": "object", "minProperties": 1, "additionalProperties": {
                                                "type": "object", "additionalProperties": False,
                                                "required": ["delta_v_ev", "correction_term_index", "source_ref"],
                                                "properties": {
                                                    "delta_v_ev": {"type": "number"},
                                                    "correction_term_index": {"type": "integer", "minimum": 0},
                                                    "source_ref": {"type": "string", "minLength": 1},
                                                },
                                            }},
                                        },
                                    },
                                },
                                "required": ["correction_model", "source_ref", "dielectric_tensor",
                                             "cell_lengths_angstrom"],
                            },
                            "phase_constraints": {
                                "type": "array", "minItems": 1, "maxItems": 128,
                                "description": "Constrain sum(coefficients * chemical potentials) <= upper_ev, or require equality using relation=equal for host equilibrium.",
                                "items": {"type":"object","additionalProperties":False,
                                          "properties":{"coefficients":{"type":"object","additionalProperties":{"type":"number"}},
                                                        "upper_ev":{"type":"number"}, "reference":{"type":"string","minLength":1},
                                                        "relation":{"enum":["at_most","equal"]}},
                                          "required":["coefficients","upper_ev","reference"]},
                            },
                            "chemical_bounds_ev": {"type": "object", "additionalProperties": {
                                "type": "array", "minItems": 2, "maxItems": 2, "items": {"type":"number"}}},
                            "states": {"type": "object", "additionalProperties": {
                                "type": "object", "additionalProperties": False,
                                "properties": {
                                    "charge_state": {"type": "integer"},
                                    "correction_terms_ev": {"type": "array", "items": {"type": "number"}},
                                    "correction_evidence_refs": {"type": "array", "items": {"type": "string"}},
                                }, "required": ["charge_state"]}},
                        },
                        "required": ["band_gap_ev", "band_edge_ref", "chemical_bounds_ev", "states"],
                    },
                    "formation": {
                        "type": "object", "additionalProperties": False,
                        "description": "Static defect and pristine subdirectory, same cell and settings. E_F relative to VBM. Corrections in eV.",
                        "properties": {
                            "pristine_directory": {"type": "string", "minLength": 1},
                            "thermal": {
                                "type": "object", "additionalProperties": False,
                                "description": "Use matching defect and pristine vib/ files. Supply per-atom chemical potential adjustments at this temperature for all exchanged species.",
                                "properties": {
                                    "temperature_k": {"type":"number","exclusiveMinimum":0},
                                    "defect_modes": {"type":"integer","minimum":1},
                                    "pristine_modes": {"type":"integer","minimum":1},
                                    "pressure_gpa": {"type": "number"},
                                    "reservoir_reference_pressure_gpa": {"type": "number"},
                                    "reference_ref": {"type":"string","minLength":1},
                                    "reservoir_adjustments_ev": {"type":"object","additionalProperties":{"type":"number"}},
                                },
                                "required":["temperature_k","defect_modes","pristine_modes","reference_ref","reservoir_adjustments_ev"],
                            },
                            "chemical_potentials_ev": {"type": "object", "additionalProperties": {"type": "number"}},
                            "chemical_potential_set_ref": {"type": "string", "minLength": 1},
                            "reference_state_refs": {"type": "array", "items": {"type": "string"}},
                            "charge_state": {"type": "integer"},
                            "fermi_level_ev": {"type": "number"},
                            "valence_band_max_ev": {"type": "number"},
                            "correction_terms_ev": {"type": "array", "items": {"type": "number"}},
                            "correction_evidence_refs": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["pristine_directory", "chemical_potentials_ev", "chemical_potential_set_ref",
                                     "reference_state_refs", "charge_state"],
                    },
                    "expected_frequency_modes": {"type": "integer", "minimum": 1,
                        "description": "For dimer, check vib/ against CONTCAR and require one imaginary mode."},
                    "temperature_k": {"type": "number", "exclusiveMinimum": 0},
                    "harmonic_grid": {
                        "type": "object", "additionalProperties": False,
                        "description": "Evaluate one fixed-cell frequency spectrum at increasing temperatures. Optional pressure adds pV from the supplied POSCAR cell.",
                        "properties": {
                            "temperatures_k": {"type": "array", "minItems": 1, "maxItems": 64,
                                               "items": {"type": "number", "exclusiveMinimum": 0}},
                            "minimum_frequency_cm1": {"type": "number", "exclusiveMinimum": 0},
                            "require_active_mode_count": {"type": "boolean"},
                            "pressure_gpa": {"type": "number"},
                        },
                        "required": ["temperatures_k"],
                    },
                    "series_directories": {
                        "type": "array", "minItems": 1, "maxItems": 128, "uniqueItems": True,
                        "items": {"type": "string"},
                        "description": "Independent local child directories under workdir. Returns ready and retry lists.",
                    },
                    "axis_checks": {
                        "type": "object",
                        "description": "Other independent scans under workdir/<axis>/point-*. Each requires values and tolerance in the primary observable unit. Optionally override expected_settings, max_additional_values and input_sha256_by_point per axis. Only fixed kpoints/encut scans inherit or override force_tolerance_ev_per_ang. Supply vacuum_angstrom for layers and matching relaxed_clean_references for paired scans.",
                    },
                    "input_sha256_by_point": {
                        "type": "object",
                        "description": "Bind every point in the primary convergence scan, including reference roles, to reviewed SHA-256 values for the four input files.",
                        "additionalProperties": {
                            "type": "object", "additionalProperties": False,
                            "required": ["POSCAR", "INCAR", "KPOINTS", "POTCAR"],
                            "properties": {
                                name: {"type": "string", "pattern": "^[a-f0-9]{64}$"}
                                for name in ("POSCAR", "INCAR", "KPOINTS", "POTCAR")
                            },
                        },
                    },
                    "free_energy": {
                        "type": "object",
                        "description": (
                            "Replay matching vib/POSCAR and vib/OUTCAR for the selected point. Each states role needs "
                            "structure_sha256 and expected_mode_count (positive integer, or active_dof for a "
                            "complete finite-difference subspace with executed IBRION=5/6). "
                            "Supply temperature_k and reference_ref. Optional "
                            "require_active_mode_count and minimum_frequency_cm1 check the vibrational subspace. "
                            "Surfaces use reference_adjustment_ev_per_bulk_cell. Optional temperatures_k evaluates a fixed geometry grid. "
                            "An excess-species surface also needs reservoir_chemical_potentials_ev, one species-to-eV map per temperature. "
                            "Adsorption uses reference_adjustment_ev_per_molecule and che (convention, potential_v, potential_reference_v, "
                            "ph, ph_reference, electrons_consumed and protons_consumed per molecule). Choose at most one solution "
                            "activity correction or gas_reference (pressure_bar, reference_pressure_bar, temperature_k, reference_ref)."
                        ),
                    },
                    "modeling_request": {
                        "type": "object",
                        "description": (
                            "For task_family=convergence, supply source_structure, increasing values and axis encut, "
                            "kpoints, vacuum, layers (add vacuum_angstrom), supercell, volume (EOS), or encut_kpoints "
                            "(values with two encut and two kpoints levels). Fixed-geometry encut, kpoints and "
                            "encut_kpoints scans without surface references accept selective_dynamics_flags "
                            "(N x 3 direct-axis booleans, true for mobile). Fully fixed atoms must match the snapshot. "
                            "For one of those fixed scans use structure_path (absolute or relative to workdir) "
                            "and periodic_boundary_flags in place of source_structure and flags. Pin with "
                            "expected_structure_sha256. For single-axis preflight supply the other parameter "
                            "in analysis_parameters.expected_settings (mesh or ENCUT). "
                            "Preflight previews bundles. Acceptance checks each generated directory. "
                            "Keep OUTCAR plain and provide exactly one of vasprun.xml or vasprun.xml.gz. "
                            "Separate local read-only axis=height: provide values (increasing angstrom), energy_ev "
                            "(force-consistent energies), normal_force_ev_per_ang (sum of raw adsorbate forces "
                            "projected along increasing height) for one rigid scan instead of a structure. "
                            "At least three aligned entries. This is not an execution receipt."
                        ),
                    },
                    "analysis_parameters": {
                        "type": "object",
                        "properties": {
                            "force_tolerance_ev_per_ang": {
                                "type": "number", "exclusiveMinimum": 0,
                                "description": (
                                    "For height: weak normal force threshold. Otherwise optional for fixed-geometry "
                                    "kpoints or encut without surface references. "
                                    "Require the maximum same-site Cartesian force difference (eV/angstrom) "
                                    "over all pairs of remaining points as well as the energy tolerance."
                                ),
                            },
                        },
                        "additionalProperties": True,
                        "description": (
                            "For axis=height only, use policy=rigid-height-series.v1, force_tolerance_ev_per_ang "
                            "and positive derivative_tolerance_ev_per_ang (limit on |F + dE/dz|). "
                            "Otherwise use policy=static-specialized-series.v1 and tolerance_ev_per_atom. For axis=volume "
                            "replace the tolerance with max_fit_residual_ev and select eos_model: birchmurnaghan, vinet or murnaghan. For a surface "
                            "observable replace that tolerance and supply reference_structure and reference_kpoints. "
                            "Excess species require reservoirs with anchor element, reference_ref, chemical_potentials_ev, bounds_ev "
                            "and integer 2x2 in_plane_matrix mapping bulk to source. Thermal review needs reservoir_ref and reservoir_temperature_k. "
                            "surface_energy requires bulk reference, surface_faces=symmetric or asymmetric_average "
                            "and tolerance_ev_per_angstrom2. adsorption_energy requires molecular reference, "
                            "adsorbate_indices_1based and tolerance_ev_per_adsorbate. Optional adsorbed_faces "
                            "(1 or 2) sets the area for mean adsorption energy and molecule density per adsorbed area. "
                            "Projected values use one cell footprint. A supercell scan repeats the adsorbates too, "
                            "so it tests fixed coverage, not dilution. clean_reference defaults to frozen. "
                            "To compare both, supply relaxed_force_threshold_ev_per_ang and relaxed_clean_references "
                            "in scan order, each with structure, relaxation_ref and indices_in_clean_order_1based "
                            "(relaxed indices in generated clean POSCAR order). Set clean_reference=relaxed "
                            "to select by relaxed values. Static energies are recomputed for all geometries. "
                            "Optional expected_settings locks executed ENCUT, ISPIN, ISMEAR, SIGMA, LSOL, EFIELD, "
                            "mesh, scheme or shift; omit the scanned setting. For plateau scans, max_additional_values "
                            "bounds the budget in distinct values. Read details.refinement for the conditional minimum. "
                            "Optional maximum_reciprocal_spacing_inv_angstrom sets three reciprocal spacing bounds for non-reference observations. "
                            "Use null to leave a direction unrestricted. "
                            "For encut_kpoints add interaction_tolerance_ev_per_atom and use both tolerances. "
                            "Read executed_scan_settings on each successful point and differing_settings when methods split. "
                            "Optional surface_terminations identifies the two faces; give surface_reference_in_plane_matrix "
                            "for labeled stoichiometric faces. For extra adsorption species supply "
                            "adsorption_reservoirs with molecules_in_source, reference_ref, chemical_potentials_ev and bounds_ev."
                        ),
                    },
                    "remote_root": {"type": "string"},
                    "remote_fixture_mode": {"type": "string"},
                    "remote_max_file_bytes": {"type": "integer"},
                },
                required=["workdir", "task_family"],
            ),
            handler=_handlers["vasp_task_family_check"],
        ),
    ]


def neb_tools(_handlers) -> list[ToolSpec]:
    return [
        ToolSpec(
            name="vasp_neb_band_diagnostics",
            description="Read one NEB band from a recorded remote parent_task_id or local source_dir under project_root. Returns aligned optimizer maxima and verified atom rankings (eV/Å), unverified_atom_projections by image, OSZICAR magnetization (μB) and recent steps. Partial evidence cannot qualify a barrier. "
                        "核对 NEB 各图像力收敛、电子失败和最近共同步。区分能量最高点与投影力过大的图像。",
            input_schema=object_schema({
                "project_root": {"type": "string", "minLength": 1},
                "source_dir": {"type": "string", "minLength": 1},
                "parent_task_id": {"type": "string", "minLength": 1},
                "collection_record_ref": {
                    "type": "string", "minLength": 1,
                    "description": "Read only this current project NEB event's retained local files, "
                                   "checking recorded hashes. Exclusive with parent_task_id and source_dir. "
                                   "See last_common_sample for the latest aligned internal energy maximum, not a barrier.",
                },
                "history_steps": {"type": "integer", "minimum": 1, "maximum": 20, "default": 3},
                "moment_atoms_1based": {
                    "type": "array", "items": {"type": "integer", "minimum": 1},
                    "minItems": 1, "maxItems": 32, "uniqueItems": True,
                    "description": "Track collinear OUTCAR site projections (μB) for these POSCAR indices. Defaults to top_atoms by absolute moment per image. Band changes scan all sites.",
                },
                "top_atoms": {"type": "integer", "minimum": 1, "maximum": 10000, "default": 3},
            }, required=["project_root"]),
            handler=_handlers["vasp_neb_band_diagnostics"],
            annotations={"readOnlyHint": True, "destructiveHint": False, "openWorldHint": True},
        ),
        ToolSpec(
            name="vasp_neb_runtime_recovery",
            description="Inspect a recorded remote NEB task and comparable launches. Explicit execute permits one guarded clean retry after a confirmed early SIGSEGV. An ionic footer in the job log requires continuation review, not a startup retry.",
            input_schema=object_schema({
                "project_root": {"type": "string", "minLength": 1},
                "task_id": {"type": "string", "minLength": 1},
                "execute": {"type": "boolean", "default": False},
                "expected_job_id": {"type": "string", "pattern": "^[0-9]+$"},
                "project_lease_path": {"type": "string"},
                "strategy": {"type": "string", "enum": ["stack", "disable_scalapack", "combined"]},
            }, required=["project_root", "task_id"]),
            handler=_handlers["vasp_neb_runtime_recovery"],
            annotations={"readOnlyHint": False, "destructiveHint": False, "openWorldHint": True},
        ),
        ToolSpec(
            name="vasp_neb_input_consistency_gate",
            description="Check NEB endpoint POSCAR consistency and key INCAR/IMAGES settings before VASP NEB submit.",
            input_schema=object_schema(
                {
                    "initial_poscar": {"type": "string"},
                    "final_poscar": {"type": "string"},
                    "incar": {"type": "object"},
                    "neb_images": {"type": "integer", "minimum": 1, "maximum": 32,
                                   "description": "Intermediate images only. Both endpoints are additional."},
                    "interpolation": {
                        "type": "object", "additionalProperties": False,
                        "description": "Prepare a read-only interpolation in initial POSCAR order. An explicit permutation can align distinct final species blocks for interpolation only; raw files are unchanged.",
                        "properties": {
                            "request_id": {"type": "string", "minLength": 1},
                            "periodic_boundary_flags": {
                                "type": "array", "items": {"type": "boolean"}, "minItems": 3, "maxItems": 3,
                            },
                            "shortest_cartesian": {"type": "boolean"},
                            "final_indices_for_initial_zero_based": {
                                "type": "array", "items": {"type": "integer", "minimum": 0}, "minItems": 1,
                            },
                        },
                        "required": ["request_id", "periodic_boundary_flags", "shortest_cartesian",
                                     "final_indices_for_initial_zero_based"],
                    },
                    "recovery_source_dir": {"type": "string", "description":
                        "Original local NEB input root. Compare against the candidate under 00/POSCAR and NN/POSCAR. Read only."},
                },
                required=["initial_poscar", "final_poscar"],
            ),
            handler=_handlers["vasp_neb_input_consistency_gate"],
        ),
        ToolSpec(
            name="stage_vasp_neb_continuation",
            description=(
                "Preview or locally stage an NEB continuation as a content-addressed NN/POSCAR "
                "layout. Reports reviewed geometry even when local root inputs are missing. Never submits."
            ),
            input_schema=object_schema(
                {
                    "source_root": {"type": "string"},
                    "staging_root": {"type": "string"},
                    "task_id": {"type": "string"},
                    "neb_images": {"type": "integer", "minimum": 1},
                    "submit_script_name": {"type": "string"},
                    "dry_run": {"type": "boolean"},
                    "write": {"type": "boolean"},
                    "authorization_ticket_path": {"type": "string"},
                },
                required=[
                    "source_root",
                    "staging_root",
                    "task_id",
                    "neb_images",
                    "submit_script_name",
                ],
            ),
            handler=_handlers["stage_vasp_neb_continuation"],
            annotations={
                "readOnlyHint": False,
                "destructiveHint": False,
                "idempotentHint": True,
                "openWorldHint": False,
            },
        ),
        ToolSpec(
            name="prepare_vasp_neb_continuation_submission",
            description=(
                "Create one signed, project-local NEB continuation preparation from a "
                "root-bound real-compute ticket and an existing signed input approval. "
                "It never stages remotely or submits a job."
            ),
            input_schema=object_schema(
                {
                    "submission_locator": {"type": "string"},
                    "approval_ref": {
                        "type": "object",
                        "properties": {
                            "ref_id": {"type": "string"},
                            "ref_type": {"type": "string"},
                        },
                        "required": ["ref_id", "ref_type"],
                        "additionalProperties": False,
                    },
                    "authorization_ticket_path": {"type": "string"},
                    "ticket_root": {"type": "string"},
                },
                required=[
                    "submission_locator",
                    "approval_ref",
                    "authorization_ticket_path",
                ],
            ),
            handler=_handlers["prepare_vasp_neb_continuation_submission"],
            annotations={
                "readOnlyHint": False,
                "destructiveHint": False,
                "idempotentHint": True,
                "openWorldHint": False,
            },
        ),
        ToolSpec(
            name="issue_vasp_neb_continuation_submission",
            description=(
                "Issue one canonical VASP submission locator/ref from a signed, "
                "project-local NEB continuation preparation. It never submits a job."
            ),
            input_schema=object_schema(
                {
                    "submission_locator": {"type": "string"},
                    "preparation_ref": {
                        "type": "object",
                        "properties": {
                            "ref_id": {"type": "string"},
                            "ref_type": {"type": "string"},
                        },
                        "required": ["ref_id", "ref_type"],
                        "additionalProperties": False,
                    },
                },
                required=["submission_locator", "preparation_ref"],
            ),
            handler=_handlers["issue_vasp_neb_continuation_submission"],
            annotations={
                "readOnlyHint": False,
                "destructiveHint": False,
                "idempotentHint": True,
                "openWorldHint": False,
            },
        ),
        ToolSpec(
            name="vasp_neb_check",
            description="Emit bounded local or remote NEB per-image completeness observations without scientific qualification.",
            input_schema=object_schema(vasp_neb_parser_schema_properties(_handlers)),
            handler=_handlers["vasp_neb_check"],
            examples=(
                {"workdir": "D:/vasp/neb"},
                {
                    "backend": "remote",
                    "target": "yzw-cluster",
                    "remote_workdir": "/home/user/vasp/neb",
                },
            ),
        ),
        ToolSpec(
            name="vasp_neb_qualify_barrier",
            description=(
                "Evaluate a preassembled evidence-bound VASP NEB barrier request; "
                "optionally prepare local frequency inputs from the reviewed transition image."
            ),
            input_schema=object_schema(
                {
                    "request": {"type": "object"},
                    "prepare_ts_frequency": {
                        "type": "object",
                        "properties": {
                            "neb_workdir": {"type": "string"},
                            "output_directory": {
                                "type": "string",
                                "description": "New local directory under neb_workdir.",
                            },
                            "potim_angstrom": {"type": "number", "exclusiveMinimum": 0},
                            "selective_dynamics_policy": {
                                "type": "object",
                                "description": "Zero-based atom groups covering the selected image. Preserves existing "
                                               "fixed components; new whole-atom freezes use local VASPKIT 402 "
                                               "with geometry and mask readback.",
                            },
                        },
                        "required": ["neb_workdir", "output_directory", "potim_angstrom"],
                        "additionalProperties": False,
                    },
                    "harmonic_correction": {
                        "type": "object",
                        "properties": {
                            "temperature_k": {"type": "number", "exclusiveMinimum": 0},
                            "temperatures_k": {"type": "array", "minItems": 1, "maxItems": 64,
                                               "items": {"type": "number", "exclusiveMinimum": 0}},
                            "fixed_cell_enthalpy": {
                                "type": "object", "additionalProperties": False,
                                "description": "Opt-in E + U_vib + pV at a common fixed cell, with each bound POSCAR beside its frequency OUTCAR.",
                                "properties": {
                                    "pressure_gpa": {"type": "number", "minimum": 0},
                                    "reference_state": {"type": "string", "minLength": 1},
                                },
                                "required": ["pressure_gpa", "reference_state"],
                            },
                            "minimum_frequency_cm1": {"type": "number", "exclusiveMinimum": 0},
                            "expected_mode_count": {"type": "integer", "minimum": 2},
                            "reuse_frequency_observations": {
                                "type": "boolean",
                                "description": "Reuse validated local frequency spectra and mode vectors across temperature grids and processes under CHEM_COMPUTE_EVIDENCE_ROOT.",
                            },
                            "frequency_input_sha256": {
                                "type": "object", "additionalProperties": False,
                                "description": "Bind each collected frequency INCAR, KPOINTS and POTCAR to a reviewed digest. Requires frequency_structures and the matching POSCAR beside each OUTCAR.",
                                "properties": {
                                    role: {
                                        "type": "object", "additionalProperties": False,
                                        "minProperties": 1,
                                        "properties": {
                                            name: {"type": "string", "pattern": "^[a-f0-9]{64}$"}
                                            for name in ("INCAR", "KPOINTS", "POTCAR")
                                        },
                                    }
                                    for role in ("initial", "transition", "final")
                                },
                            },
                            "initial_outcar": {"type": "string"},
                            "transition_outcar": {"type": "string"},
                            "direction": {
                                "type": "object", "additionalProperties": False,
                                "properties": {
                                    "image_structures": {"type":"array","items":{"type":"string","minLength":1},"minItems":1},
                                    "min_overlap": {"type":"number","exclusiveMinimum":0,"maximum":1},
                                    "displacement_angstrom": {"type":"number","exclusiveMinimum":0},
                                    "downhill": {
                                        "type":"object", "additionalProperties":False,
                                        "description":"Ordered local relaxation segments per direction. Compare absolute TOTEN to the same NEB energy zero.",
                                        "properties":{
                                            "forward":{"type":"array","minItems":1,"maxItems":32,"items":{"type":"string"}},
                                            "reverse":{"type":"array","minItems":1,"maxItems":32,"items":{"type":"string"}},
                                            "energy_kind":{"enum":["TOTEN"]},
                                            "reuse_observations":{"type":"boolean"},
                                            "distance_tolerance_angstrom":{"type":"number","exclusiveMinimum":0},
                                            "energy_tolerance_ev":{"type":"number","exclusiveMinimum":0},
                                        },
                                        "required":["forward","reverse","energy_kind","distance_tolerance_angstrom","energy_tolerance_ev"],
                                    },
                                },
                                "required": ["image_structures","min_overlap","displacement_angstrom"],
                                "description": "One local geometry file per ordered image. Orient the imaginary mode toward the final image. Missing or mismatched files return retry_images.",
                            },
                            "final_outcar": {"type": "string"},
                            "frequency_structures": {
                                "type": "object",
                                "description": "Match the initial, transition and final frequency POSCARs against the corresponding observed NEB structures.",
                                "properties": {
                                    "initial": {"type": "string"}, "transition": {"type": "string"}, "final": {"type": "string"},
                                },
                                "required": ["initial", "transition", "final"],
                                "additionalProperties": False,
                            },
                            "endpoint_comparison": {
                                "type": "object",
                                "description": "Compare initial and final free_energy.path_endpoint records at identical coverage and reservoir conditions. Supply tolerance_ev per cell and a TOTEN neb_reference when the static energy uses a different convention.",
                                "properties": {
                                    "initial": {"type": "object"}, "final": {"type": "object"},
                                    "tolerance_ev": {"type": "number", "exclusiveMinimum": 0},
                                },
                                "required": ["initial", "final", "tolerance_ev"],
                                "additionalProperties": False,
                            },
                        },
                        "required": [
                            "temperature_k",
                            "expected_mode_count",
                            "initial_outcar",
                            "transition_outcar",
                            "final_outcar",
                        ],
                        "additionalProperties": False,
                    },
                },
                required=["request"],
            ),
            handler=_handlers["vasp_neb_qualify_barrier"],
        ),
        ToolSpec(
            name="vasp_neb_qualify_project",
            description=(
                "Resolve current signed project evidence and qualify a completed VASP NEB "
                "from project_root plus task_ref; never runs VASP."
            ),
            input_schema=object_schema(
                {
                    "project_root": {"type": "string"},
                    "task_ref": {
                        "type": "object",
                        "properties": {
                            "ref_id": {"type": "string"},
                            "ref_type": {"type": "string"},
                        },
                        "required": ["ref_id", "ref_type"],
                        "additionalProperties": False,
                    },
                },
                required=["project_root", "task_ref"],
            ),
            handler=_handlers["vasp_neb_qualify_project"],
        ),
    ]


def _vacuum_windows() -> JsonDict:
    return {
        "type": "object", "additionalProperties": False, "minProperties": 1,
        "properties": {
            side: {
                "type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1},
                "minItems": 2, "maxItems": 2,
            }
            for side in ("upper", "lower")
        },
        "description": "Disjoint lower/upper fractional intervals [lo,hi) along the selected axis (c for series).",
    }


def family_gate_tools(_handlers) -> list[ToolSpec]:
    return [
        ToolSpec(
            name="vasp_dos_band_check",
            description="Check DOS/band prerequisites and output artifacts such as DOSCAR, EIGENVAL, PROCAR, and vasprun.xml.",
            input_schema=object_schema({"workdir": {"type": "string"}}, required=["workdir"]),
            handler=lambda arguments: _handlers["vasp_family_result"](
                Path(str(arguments["workdir"])).resolve(), "dos_band", "acceptance"
            ),
        ),
        ToolSpec(
            name="vasp_phonon_check",
            description="Check phonon/DFPT/frozen-phonon input and force-constant artifact readiness.",
            input_schema=object_schema({"workdir": {"type": "string"}}, required=["workdir"]),
            handler=lambda arguments: _handlers["vasp_family_result"](
                Path(str(arguments["workdir"])).resolve(), "phonon", "acceptance"
            ),
        ),
        ToolSpec(
            name="vasp_aimd_check",
            description="Check AIMD trajectory, ensemble, step-count, and drift-readiness artifacts.",
            input_schema=object_schema({"workdir": {"type": "string"}}, required=["workdir"]),
            handler=lambda arguments: _handlers["vasp_family_result"](
                Path(str(arguments["workdir"])).resolve(), "aimd", "acceptance"
            ),
        ),
        ToolSpec(
            name="vasp_soc_magnetism_check",
            description=(
                "Check magnetic settings and optionally read final collinear moments in POSCAR order. "
                "用 include_site_moments 核对不同吸附位置的末态局域磁矩与磁序变化, 不以总磁矩代替。"
            ),
            input_schema=object_schema(
                {
                    "workdir": {"type": "string"},
                    "include_site_moments": {
                        "type": "boolean",
                        "description": "Read final converged collinear moments with OUTCAR and structure hashes. Check site_magnetization.status and geometry_check independently.",
                    },
                    "anisotropy_directories": {
                        "type": "array", "minItems": 2, "maxItems": 128, "uniqueItems": True,
                        "items": {"type": "string", "minLength": 1},
                        "description": "Static SOC subdirectories differing only in SAXIS. Supply one stable run per OUTCAR. Add compare_magnetic_axes to verify final moment directions.",
                    },
                    "compare_magnetic_axes": _magnetic_axis_review_schema(),
                    "spin_comparison": {
                        "type": "object",
                        "description": "Compare static collinear MAGMOM seeds at fixed geometry, retaining every solution.",
                        "properties": {
                            "other_workdirs": {
                                "type": "array",
                                "items": {"type": "string"},
                                "minItems": 1,
                                "uniqueItems": True,
                            },
                            "fragment_indices_1based": {
                                "type": "array",
                                "items": {"type": "integer", "minimum": 1},
                                "minItems": 1,
                                "uniqueItems": True,
                            },
                            "near_degeneracy_ev": {"type": "number", "minimum": 0},
                            "project_binding": {
                                "type": "object",
                                "description": "Match latest verified remote collections in workdir then other_workdirs order. Use the collected calculation ID and prepared input revision. No user digests.",
                                "additionalProperties": False,
                                "required": ["project_root", "tasks"],
                                "properties": {
                                    "project_root": {"type": "string", "minLength": 1},
                                    "tasks": {
                                        "type": "array", "minItems": 2, "maxItems": 100,
                                        "uniqueItems": True,
                                        "items": {
                                            "type": "object", "additionalProperties": False,
                                            "required": ["task_id", "calculation_id", "job_id", "input_revision"],
                                            "properties": {
                                                "task_id": {"type": "string", "minLength": 1},
                                                "job_id": {"type": "string", "minLength": 1},
                                                "calculation_id": {"type": "string", "pattern": r"^calculation\.[0-9a-f]{64}$"},
                                                "input_revision": {"type": "integer", "minimum": 1},
                                            },
                                        },
                                    },
                                },
                            },
                        },
                        "required": [
                            "other_workdirs",
                            "fragment_indices_1based",
                            "near_degeneracy_ev",
                        ],
                        "additionalProperties": False,
                    },
                },
                required=["workdir"],
            ),
            handler=_handlers["vasp_soc_magnetism_check"],
        ),
        ToolSpec(
            name="vasp_charge_post_check",
            description="Prepare or analyze charge-difference, ELF and LOBSTER inputs and results, review each LOCPOT surface against OUTCAR Fermi, or fit a fixed-charge work-function series.",
            input_schema=object_schema(
                {
                    "workdir": {"type": "string"},
                    "inspect_elf": {
                        "type": "boolean",
                        "description": "Inspect a local ELFCAR grid and spin-channel ranges.",
                    },
                    "work_function": object_schema({
                        "outcar": {"type": "string", "default": "OUTCAR"},
                        "locpot": {"type": "string", "default": "LOCPOT"},
                        "axis": {"enum": ["a", "b", "c"], "default": "c"},
                        "origin_fraction": {"type": "number", "minimum": 0, "exclusiveMaximum": 1},
                        "component": {"enum": ["scalar", "spin_up", "spin_down"]},
                        "windows": _vacuum_windows(),
                        "max_range_ev": {"type": "number", "minimum": 0},
                        "minimum_clearance_angstrom": {"type": "number", "minimum": 0},
                    }, required=["windows", "max_range_ev"]),
                    "fixed_charge_series": {
                        "type": "object",
                        "properties": {
                            "vacuum_side": {"type": "string", "enum": ["upper", "lower", "mean"]},
                            "reference_energy_ev": {
                                "type": "number",
                                "description": "Absolute electrode zero in eV. Defaults to the requested electrode scale; no implicit pH shift.",
                            },
                            "reference_energy_scale": {
                                "enum": ["SHE", "RHE"],
                                "description": "Explicit scale of reference_energy_ev. Set electrode to the output scale and supply reference_ref. For RHE on either side provide ph and temperature_k; ideal SHE/RHE conversion at those same conditions.",
                            },
                            "target_potentials_v": {"type": "array", "items": {"type": "number"},
                                                    "minItems": 1, "maxItems": 256},
                            "electrode": {"enum": ["SHE", "RHE", "custom"]},
                            "reference_ref": {"type": "string", "minLength": 1},
                            "energy_convention": {"enum": ["vacuum_minus_fermi"]},
                            "reference_uncertainty_v": {"type": "number", "minimum": 0},
                            "target_tolerance_v": {"type": "number", "exclusiveMinimum": 0},
                            "ph": {"type": "number"},
                            "temperature_k": {"type": "number", "exclusiveMinimum": 0},
                            "target_potential_v": {
                                "type": "number",
                                "description": "Interpolate a trial charge only within the observed monotone potential range.",
                            },
                            "locpot_windows": _vacuum_windows(),
                            "locpot_component": {"enum": ["scalar", "spin_up", "spin_down"]},
                            "max_range_ev": {
                                "type": "number", "minimum": 0,
                                "description": "Required for varying LOCPOT windows. Without it, only numerically constant windows (1e-10 eV from the voltage fit resolution plus roundoff) may enter a fit.",
                            },
                            "points": {
                                "type": "array",
                                "minItems": 2,
                                "maxItems": 24,
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "charge_e": {"type": "number"},
                                        "outcar": {"type": "string"},
                                        "locpot": {"type": "string"},
                                    },
                                    "required": ["charge_e", "outcar"],
                                    "additionalProperties": False,
                                },
                            },
                        },
                        "required": ["vacuum_side", "reference_energy_ev", "points"],
                        "additionalProperties": False,
                    },
                    "prepare_elf": {
                        "type": "object",
                        "properties": {
                            "structure": {
                                "type": "string",
                                "description": "Final structure file under workdir.",
                            },
                            "output_directory": {
                                "type": "string",
                                "description": "New directory under workdir.",
                            },
                        },
                        "required": ["structure", "output_directory"],
                        "additionalProperties": False,
                    },
                    "prepare_lobster_reference": {
                        "type": "object",
                        "properties": {
                            "structure": {"type": "string"},
                            "output_directory": {"type": "string"},
                            "lobsterin": {
                                "type": "string",
                                "description": "Reviewed LOBSTER input file under workdir.",
                            },
                            "nbands": {
                                "type": "integer",
                                "minimum": 1,
                                "description": "Explicit NBANDS for the chosen LOBSTER basis.",
                            },
                        },
                        "required": ["structure", "output_directory", "lobsterin", "nbands"],
                        "additionalProperties": False,
                    },
                    "prepare_fragments": {
                        "type": "object",
                        "properties": {
                            "system": {"type": "string"},
                            "system_structure": {
                                "type": "string",
                                "description": "Mother POSCAR/CONTCAR under workdir. With fft_grid, prepare system, slab and adsorbate together.",
                            },
                            "fft_grid": {
                                "type": "array",
                                "items": {"type": "integer", "minimum": 1},
                                "minItems": 3,
                                "maxItems": 3,
                            },
                            "adsorbate_indices": {
                                "type": "array",
                                "items": {"type": "integer", "minimum": 0},
                                "minItems": 1,
                                "uniqueItems": True,
                            },
                            "output_directory": {
                                "type": "string",
                                "description": "New directory under workdir for slab and adsorbate inputs.",
                            },
                            "reference_inputs": {
                                "type": "string",
                                "description": "For neutral preparation only. Directory under workdir with matching INCAR, POTCAR and KPOINTS (or INCAR KSPACING). A parent CHGCAR must match the PAW neutral count within 0.001 e. Requires output_directory.",
                            },
                            "nbands_reference_outcar": {
                                "type": "string",
                                "description": "Optional OUTCAR under workdir for a separate NBANDS recommendation. Written inputs retain the reference INCAR settings.",
                            },
                        },
                        "required": ["adsorbate_indices"],
                        "oneOf": [
                            {"required": ["system"]},
                            {"required": ["system_structure", "fft_grid"]},
                        ],
                        "additionalProperties": False,
                    },
                    "charge_difference": {
                        "type": "object",
                        "properties": {
                            "system": {"type": "string"},
                            "slab": {"type": "string"},
                            "adsorbate": {"type": "string"},
                            "axis": {"enum": ["a", "b", "c"], "default": "c",
                                     "description": "Average over planes of constant fractional coordinate."},
                            "verify_reference_inputs": {
                                "type": "boolean",
                                "description": "Compare explicit ENCUT and dipole settings in the INCAR beside each CHGCAR before subtraction.",
                            },
                            "volume_output": {
                                "type": "string",
                                "description": "Optional new CHGDIFF output path under workdir.",
                            },
                        },
                        "required": ["system", "slab", "adsorbate"],
                        "additionalProperties": False,
                    },
                },
                required=["workdir"],
            ),
            handler=_handlers["vasp_charge_post_check"],
        ),
        ToolSpec(
            name="vasp_defect_check",
            description="Check charged-defect VASP artifacts, charge state hints, corrections, and potential alignment inputs.",
            input_schema=object_schema({"workdir": {"type": "string"}}, required=["workdir"]),
            handler=lambda arguments: _handlers["vasp_family_result"](
                Path(str(arguments["workdir"])).resolve(), "defect", "acceptance"
            ),
        ),
        ToolSpec(
            name="vasp_hybrid_check",
            description="Check HSE/hybrid/GW/RPA prerequisites and expensive-run restart artifacts.",
            input_schema=object_schema({"workdir": {"type": "string"}}, required=["workdir"]),
            handler=lambda arguments: _handlers["vasp_family_result"](
                Path(str(arguments["workdir"])).resolve(), "hybrid", "acceptance"
            ),
        ),
        ToolSpec(
            name="vasp_elastic_eos_check",
            description="Check elastic/stress/EOS series directories and stress/volume output readiness.",
            input_schema=object_schema({"workdir": {"type": "string"}}, required=["workdir"]),
            handler=lambda arguments: _handlers["vasp_family_result"](
                Path(str(arguments["workdir"])).resolve(), "elastic_eos", "acceptance"
            ),
        ),
        ToolSpec(
            name="vasp_restart_check",
            description="Check restart/recovery readiness from STOPCAR/WAVECAR/CHGCAR/CONTCAR and prior stderr.",
            input_schema=object_schema({"workdir": {"type": "string"}}, required=["workdir"]),
            handler=lambda arguments: _handlers["vasp_family_result"](
                Path(str(arguments["workdir"])).resolve(), "restart", "acceptance"
            ),
        ),
    ]


def _native_phonon_schema() -> JsonDict:
    positive = {"type": "number", "exclusiveMinimum": 0}
    digest = {"type": "string", "pattern": "^[a-f0-9]{64}$"}
    vector = {"type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "number"}}
    matrix = {
        "type": "array", "minItems": 3, "maxItems": 3,
        "items": {"type": "array", "minItems": 3, "maxItems": 3,
                  "items": {"type": "integer", "minimum": -128, "maximum": 128}},
    }
    mesh = {"type": "array", "minItems": 3, "maxItems": 3,
            "items": {"type": "integer", "minimum": 1, "maximum": 64}}
    return object_schema({
        "operation": {"enum": ["plan", "solve"]},
        "unitcell_poscar": {"type": "string", "minLength": 1},
        "plan_sha256": digest,
        "reuse_observations": {"type": "boolean", "description": "Reuse unchanged verified local force frames across calls."},
        "supercell_matrix": matrix,
        "harmonic_supercell_matrix": {**matrix, "description": "Independent FC2 supercell when transport is requested."},
        "subtract_residual_forces": {"type": "boolean", "description": "Plan an undisplaced static reference for each supercell and subtract its ordered VASP forces."},
        "displacement_angstrom": {**positive, "maximum": 0.2},
        "masses_amu": {"type": "array", "minItems": 1, "maxItems": 128, "items": positive},
        "born_file": {"type": "string", "minLength": 1, "description": "Optional Phonopy BORN file in the input primitive-cell convention. Requires born_sha256."},
        "born_sha256": {**digest, "description": "SHA-256 of the BORN file. Requires born_file."},
        "mesh": mesh,
        "q_path": {"type": "array", "minItems": 1, "maxItems": 16,
                   "items": object_schema({
                       "start": vector, "end": vector, "points": {"type": "integer", "minimum": 2, "maximum": 128},
                       "labels": {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "string"}},
                   }, required=["start", "end", "points"])},
        "temperatures_k": {"type": "array", "minItems": 1, "maxItems": 32, "uniqueItems": True,
                           "items": {"type": "number", "minimum": 0}},
        "dos_sigma_thz": positive,
        "imaginary_tolerance_thz": positive,
        "enforce_acoustic_sum_rule": {"type": "boolean"},
        "rta": object_schema({
            "solver": {"enum": ["rta", "lbte"], "description": "Select native RTA (default) or direct LBTE with an RTA companion tensor."},
            "cutoff_frequency_thz": positive,
            "sigma_thz": positive,
            "temperatures_k": {"type": "array", "minItems": 1, "maxItems": 8, "uniqueItems": True,
                               "items": positive},
            "boundary_mfp_micrometre": positive,
            "cartesian_direction": vector,
            "comparison_meshes": {"type": "array", "minItems": 1, "maxItems": 2, "uniqueItems": True, "items": mesh},
            "comparison_tolerance_w_m_k": positive,
        }, required=["cutoff_frequency_thz", "sigma_thz", "temperatures_k"]),
    }, required=["operation", "unitcell_poscar", "supercell_matrix", "displacement_angstrom", "mesh",
                 "temperatures_k", "dos_sigma_thz", "imaginary_tolerance_thz", "enforce_acoustic_sum_rule"])


def _phono3py_cell_binding_schema() -> JsonDict:
    digest = {"type": "string", "pattern": "^[0-9a-fA-F]{64}$"}
    fields = {
        "phono3py_yaml": {"type": "string", "minLength": 1},
        "kappa_sha256": digest,
        "yaml_sha256": digest,
        "volume_angstrom3": {"type": "number", "exclusiveMinimum": 0},
        "volume_tolerance_angstrom3": {"type": "number", "minimum": 0},
    }
    return object_schema(fields, required=list(fields))


def _phonon_qha_schema() -> JsonDict:
    native = _native_phonon_schema()
    shared_keys = {
        "unitcell_poscar", "supercell_matrix", "displacement_angstrom", "mesh", "q_path",
        "imaginary_tolerance_thz", "enforce_acoustic_sum_rule", "reuse_observations",
        "subtract_residual_forces", "masses_amu", "born_file", "born_sha256",
    }
    force_series = object_schema(
        {key: value for key, value in native["properties"].items() if key in shared_keys},
        required=[key for key in native["required"] if key in shared_keys],
    )
    eos = {"enum": ["vinet", "murnaghan", "birch_murnaghan"]}
    point = object_schema(
        {
            "source_ref": {"type": "string", "minLength": 1},
            "structure_sha256": {"type": "string", "pattern": "^[A-Fa-f0-9]{64}$"},
            "volume_angstrom3": {"type": "number", "exclusiveMinimum": 0},
            "static_energy_ev": {"type": "number"},
            "unit_cell_atoms": {"type": "integer", "minimum": 1},
            "free_energy_kj_mol": {"type": "array", "minItems": 3, "maxItems": 128, "items": {"type": "number"}},
            "entropy_j_mol_k": {"type": "array", "minItems": 3, "maxItems": 128, "items": {"type": "number"}},
            "heat_capacity_j_mol_k": {"type": "array", "minItems": 3, "maxItems": 128, "items": {"type": "number"}},
            "imaginary_mode_count": {"type": "integer", "minimum": 0},
            "reference_ref": {"type": "string", "minLength": 1},
            "mesh_file": {"type": "string", "minLength": 1, "description":
                          "Relative phonopy mesh.yaml of the same primitive cell as the static energy and volume."},
            "mesh_source_sha256": {"type": "string", "pattern": "^[a-fA-F0-9]{64}$"},
            "force_directory": {"type": "string", "minLength": 1},
            "force_plan_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
            "born_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        },
        required=["source_ref", "volume_angstrom3", "unit_cell_atoms"],
    )
    return object_schema(
        {
            "volume_points": {"type": "array", "minItems": 5, "maxItems": 32, "items": point},
            "temperatures_k": {
                "type": "array", "minItems": 3, "maxItems": 128, "uniqueItems": True,
                "items": {"type": "number", "minimum": 0},
            },
            "pressure_gpa": {"type": "number"},
            "eos": eos,
            "mesh_soft_mode_threshold_thz": {"type": "number", "minimum": 0},
            "force_series": force_series,
            "comparison_mesh": native["properties"]["mesh"],
            "comparison_tolerance_ev_per_cell": {"type": "number", "exclusiveMinimum": 0},
            "equilibrium_temperatures_k": {
                "type": "array", "minItems": 1, "maxItems": 128, "uniqueItems": True,
                "items": {"type": "number", "minimum": 0},
            },
            "equilibrium_transport": object_schema({
                "volume_tolerance_angstrom3": {"type": "number", "minimum": 0},
                "sources": {"type": "array", "minItems": 1, "maxItems": 32, "items": object_schema({
                    "temperature_k": {"type": "number", "minimum": 0},
                    "phono3py": object_schema({
                        "kappa_file": {"type": "string", "minLength": 1},
                        "thermal_conductivity_unit": {"const": "W/m/K"},
                        "solver": {"enum": ["lbte", "rta"]},
                        "primitive_cell": _phono3py_cell_binding_schema(),
                    }, required=["kappa_file", "thermal_conductivity_unit", "primitive_cell"]),
                    "fixed_volume_angstrom3": {"type": "number", "exclusiveMinimum": 0},
                    "fixed_volume_phono3py": object_schema({
                        "kappa_file": {"type": "string", "minLength": 1,
                                       "description": "Compare in the same Cartesian frame, mesh, solver and smearing. "
                                       "A failed comparison retains the QHA tensor with partial status."},
                        "thermal_conductivity_unit": {"const": "W/m/K"},
                        "solver": {"enum": ["lbte", "rta"]},
                        "primitive_cell": _phono3py_cell_binding_schema(),
                    }, required=["kappa_file", "thermal_conductivity_unit", "primitive_cell"]),
                }, required=["temperature_k", "phono3py"])},
            }, required=["volume_tolerance_angstrom3", "sources"]),
            "sensitivity": object_schema({
                "comparison_eos": {"type": "array", "maxItems": 2, "uniqueItems": True, "items": eos},
                "comparison_pressures_gpa": {
                    "type": "array", "maxItems": 4, "uniqueItems": True, "items": {"type": "number"},
                },
                "leave_one_volume_out": {"type": "boolean"},
            }),
            "t_max": {"type": "number", "minimum": 0},
            "reference_ref": {"type": "string", "minLength": 1},
            "energy_reference": {"const": "same_unit_cell_total"},
            "transport_handoff": {
                "type": "object", "additionalProperties": False,
                "required": ["volume_source_ref", "volume_angstrom3", "temperature_k",
                             "comparison_tolerance_w_m_k", "mesh_results"],
                "properties": {
                    "volume_source_ref": {"type": "string", "minLength": 1},
                    "volume_angstrom3": {"type": "number", "exclusiveMinimum": 0},
                    "temperature_k": {"type": "array", "minItems": 1, "maxItems": 128,
                                      "uniqueItems": True, "items": {"type": "number", "minimum": 0}},
                    "comparison_tolerance_w_m_k": {"type": "number", "exclusiveMinimum": 0},
                    "mesh_results": {
                        "type": "array", "minItems": 2, "maxItems": 8,
                        "items": {
                            "type": "object", "additionalProperties": False,
                            "required": ["source_ref", "mesh", "kappa_tensors_w_m_k"],
                            "properties": {
                                "source_ref": {"type": "string", "minLength": 1},
                                "mesh": {"type": "array", "minItems": 3, "maxItems": 3,
                                         "items": {"type": "integer", "minimum": 1}},
                                "kappa_tensors_w_m_k": {
                                    "type": "array", "minItems": 1, "maxItems": 128,
                                    "items": {"type": "array", "minItems": 3, "maxItems": 3,
                                              "items": {"type": "array", "minItems": 3, "maxItems": 3,
                                                        "items": {"type": "number"}}},
                                },
                            },
                        },
                    },
                },
            },
        },
        required=["volume_points", "temperatures_k"],
    )


def output_tools(_handlers) -> list[ToolSpec]:
    return [
        ToolSpec(
            name="vasp_parse_neb",
            description="Parse bounded local or remote NEB image observations; barrier, MEP, TS, and scientific success are not qualified. "
                        "读取 NEB 反应路径目录。复核最高点和相邻图像的能量、切向投影、端点坐标。"
                        "资料齐全后用 vasp_neb_band_diagnostics 对齐步号。",
            input_schema=object_schema(vasp_neb_parser_schema_properties(_handlers)),
            handler=_handlers["vasp_parse_neb"],
            examples=(
                {"workdir": "D:/vasp/neb"},
                {
                    "backend": "remote",
                    "target": "yzw-cluster",
                    "remote_workdir": "/home/user/vasp/neb",
                },
            ),
        ),
        ToolSpec(
            name="vasp_parse_dos",
            description="按吸附物与原始位点查看投影态密度、可编辑图和 CSV。Read hash-bound vasprun.xml DOS/PDOS curves with explicit E-E_F, raw spin channels and states/eV/cell units; no scientific qualification.",
            input_schema=object_schema(
                {
                    "path": {"type": "string"},
                    "source_sha256": {"type": "string", "pattern": "^[a-fA-F0-9]{64}$"},
                    "projection": {"type": "string", "enum": ["total", "spd", "element_spd", "adsorption"]},
                    "adsorption": object_schema({
                        "candidate_manifest_path": {
                            "type": "string", "minLength": 1,
                            "description": "Native adsorption builder manifest. Resolve paths relative to XML. "
                                           "Bind exact POSCAR, not guessed final site labels.",
                        },
                        "relaxation_workdir": {
                            "type": "string", "minLength": 1,
                            "description": "Optional preceding local relaxation. Match builder POSCAR there and "
                                           "compare its verified endpoint to XML instead of the starting geometry.",
                        },
                        "groups": {
                            "type": "array", "minItems": 1, "maxItems": 3, "uniqueItems": True,
                            "items": {"type": "string", "enum": ["adsorbate", "binding_atom", "initial_site"]},
                            "description": "Defaults to adsorbate. Initial site and binding atom require directed placement.",
                        },
                        "orbital": {
                            "type": "string",
                            "enum": ["ldos", "s", "p", "d", "f", "px", "py", "pz", "dxy", "dyz", "dz2", "dxz",
                                     "dx2", "dx2_y2", "dx2-y2"],
                            "description": "Single p or d components require resolved XML projections in the "
                                           "calculation frame, not a surface- or bond-aligned rotation.",
                        },
                    }, required=["candidate_manifest_path"]),
                    "elements": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
                },
                required=["path", "source_sha256"],
            ),
            handler=_handlers["vasp_parse_dos_curves"],
        ),
        ToolSpec(
            name="vasp_parse_dos_band",
            description="Summarize native spectra or VASPKIT PDOS. Supply both collected SHA-256 digests to read only DOSCAR and EIGENVAL.",
            input_schema=object_schema(
                {
                    "workdir": {"type": "string"},
                    "source_sha256": object_schema(
                        {name: {"type": "string", "pattern": "^[a-fA-F0-9]{64}$"}
                         for name in ("DOSCAR", "EIGENVAL")},
                        required=["DOSCAR", "EIGENVAL"],
                    ),
                    "occupancy_cutoff": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 2,
                        "description": "Optional EIGENVAL minimum occupied population. Zero uses strictly positive occupancy.",
                    },
                    "projected_dos": {
                        "type": "object",
                        "properties": {
                            "file": {
                                "type": "string",
                                "description": "Unpolarized or spin-up DAT file under workdir.",
                            },
                            "spin_down_file": {
                                "type": "string",
                                "description": "Optional matching spin-down DAT file.",
                            },
                            "output_dat": {
                                "type": "string",
                                "description": "Optional new DAT table under workdir. Spin densities retain their stored signs.",
                            },
                            "output_png": {
                                "type": "string",
                                "description": "Optional PNG under workdir. Draw spin-down on the negative half-axis.",
                            },
                            "orbitals": {
                                "type": "array",
                                "items": {"type": "string"},
                                "minItems": 1,
                                "maxItems": 16,
                                "uniqueItems": True,
                            },
                        },
                        "required": ["file", "orbitals"],
                        "additionalProperties": False,
                    },
                },
                required=["workdir"],
            ),
            handler=_handlers["vasp_parse_dos_band"],
        ),
        ToolSpec(
            name="vasp_parse_aimd",
            description="Check AIMD trajectory coverage against requested and effective NSW, temperature and POTIM. Return handoff parameters only for consistent evidence. Optional Slow Growth REPORT integration.",
            input_schema=object_schema(
                {
                    "workdir": {"type": "string"},
                    "drift_window_steps": {
                        "type": "integer", "minimum": 2,
                        "description": "Fit disjoint OSZICAR windows in ps using INCAR POTIM in fs. Split at step resets and gaps.",
                    },
                    "slow_growth": {
                        "type": "object",
                        "properties": {
                            "report": {"type": "string"},
                            "coordinate_count": {"type": "integer", "minimum": 1},
                            "coordinate_index": {"type": "integer", "minimum": 1},
                        },
                        "required": ["coordinate_count", "coordinate_index"],
                        "additionalProperties": False,
                    },
                },
                required=["workdir"],
            ),
            handler=_handlers["vasp_parse_aimd"],
        ),
        ToolSpec(
            name="vasp_parse_phonon",
            description="Read phonon artifacts, compute harmonic corrections, or solve an ordered local VASP displacement force series with Phonopy/phono3py. "
                        "VASP 振动频率与零点能校正 (ZPE). 从 OUTCAR 复核位移、虚频和活动子集。CONTCAR 不能替代初始 POSCAR。",
            input_schema=object_schema(
                {
                    "workdir": {"type": "string"},
                    "qha": {
                        **_phonon_qha_schema(),
                        "description": "Run native Phonopy QHA over same-composition volume points. Static energy is eV/cell, phonon free energy is kJ/mol, entropy and Cv are J/(mol K).",
                    },
                    "native_force_series": _native_phonon_schema(),
                    "temperature_k": {"type": "number", "exclusiveMinimum": 0},
                    "expected_mode_count": {"type": "integer", "minimum": 1},
                    "transition_state": {"type": "boolean"},
                    "phase_boundaries_k": {"type":"array", "items":{"type":"number","minimum":0}},
                    "soft_mode_threshold_thz": {"type":"number","minimum":0},
                    "pressure_gpa": {"type": "number", "description": "Report F+pV using the primitive lattice in mesh.yaml at the declared pressure. This is a fixed-volume observation."},
                    "max_interpolation_error_ev": {"type":"number","minimum":0},
                    "interpolate_k": {
                        "type": "array", "minItems": 1, "maxItems": 128, "uniqueItems": True,
                        "items": {"type": "number", "minimum": 0},
                        "description": "Interpolate Helmholtz energies inside mesh_temperatures_k and report error against direct evaluation.",
                    },
                    "mesh_temperatures_k": {
                        "type": "array", "minItems": 1, "maxItems": 128, "uniqueItems": True,
                        "items": {"type": "number", "minimum": 0},
                        "description": "Weighted phonopy mesh.yaml (THz), harmonic quantities per primitive cell.",
                    },
                    "configuration_statistics": {
                        "type": "object", "additionalProperties": False,
                        "description": "Boltzmann populations of declared configurations of the same cell and reference at one temperature. Include each state's full free energy and degeneracy.",
                        "required": ["temperature_k", "reference_ref", "states"],
                        "properties": {
                            "temperature_k": {"type": "number", "exclusiveMinimum": 0},
                            "reference_ref": {"type": "string", "minLength": 1},
                            "states": {
                                "type": "array", "minItems": 2, "maxItems": 128,
                                "items": {
                                    "type": "object", "additionalProperties": False,
                                    "required": ["id", "source_ref", "free_energy_ev_per_cell", "degeneracy"],
                                    "properties": {
                                        "id": {"type": "string", "minLength": 1},
                                        "source_ref": {"type": "string", "minLength": 1},
                                        "free_energy_ev_per_cell": {"type": "number"},
                                        "degeneracy": {"type": "integer", "minimum": 1, "maximum": 1000000000},
                                    },
                                },
                            },
                        },
                    },
                    "phono3py": {
                        "type": "object", "additionalProperties": False,
                        "description": "Review aggregate phono3py HDF5 conductivity in W/m/K. Select observed temperatures, solver datasets and a Cartesian direction. Optionally bind the mesh, smearing and companion primitive cell.",
                        "required": ["kappa_file", "thermal_conductivity_unit"],
                        "properties": {
                            "kappa_file": {"type": "string", "minLength": 1},
                            "thermal_conductivity_unit": {"const": "W/m/K"},
                            "expected_mesh": {"type": "array", "minItems": 3, "maxItems": 3,
                                              "items": {"type": "integer", "minimum": 1}},
                            "expected_temperature_k": {"type": "array", "minItems": 1, "maxItems": 128,
                                                       "items": {"type": "number", "minimum": 0}},
                            "select_temperature_k": {
                                "type": "array", "minItems": 1, "maxItems": 128, "uniqueItems": True,
                                "items": {"type": "number", "minimum": 0},
                            },
                            "allow_partial_temperatures": {
                                "type": "boolean",
                                "description": "With selected temperatures, return readable rows and identify rows requiring recollection after isolated HDF5 read or tensor failures.",
                            },
                            "solver": {"enum": ["lbte", "rta"]},
                            "cartesian_direction": {"type": "array", "minItems": 3, "maxItems": 3,
                                                    "items": {"type": "number"}},
                            "expected_sigma_thz": {"type": ["number", "null"], "exclusiveMinimum": 0},
                            "expected_sigma_cutoff_width": {"type": ["number", "null"], "exclusiveMinimum": 0},
                            "harmonic_mesh": {
                                "type": "object", "additionalProperties": False,
                                "description": "Review harmonic mesh.yaml on the bound primitive lattice. Tolerances are caller-specified.",
                                "required": ["source_sha256", "soft_mode_threshold_thz", "lattice_tolerance_angstrom"],
                                "properties": {
                                    "source_sha256": {"type": "string", "pattern": "^[A-Fa-f0-9]{64}$"},
                                    "soft_mode_threshold_thz": {"type": "number", "minimum": 0},
                                    "maximum_frequency_thz": {"type": "number", "exclusiveMinimum": 0},
                                    "lattice_tolerance_angstrom": {"type": "number", "minimum": 0},
                                },
                            },
                            "primitive_cell": _phono3py_cell_binding_schema(),
                        },
                    },
                    "frequency_outcar": {
                        "type": "string",
                        "description": "Frequency OUTCAR under workdir. Defaults to vib/OUTCAR or OUTCAR, with legacy names also accepted.",
                    },
                    "include_mode_csv": {
                        "type": "boolean",
                        "description": "导出选定 OUTCAR 的振动模式 CSV (最多 8192 行), 无需温度。 "
                                       "Printed THz, cm-1 and meV, signed cm-1 and optional positive low-mode "
                                       "flag via soft_mode_threshold_thz. Not a Hessian qualification.",
                    },
                    "frequency_outcars": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "maxItems": 32,
                        "uniqueItems": True,
                        "description": "Additional frequency OUTCAR files under workdir to summarize individually.",
                    },
                },
                required=["workdir"],
            ),
            handler=_handlers["vasp_parse_phonon"],
        ),
        ToolSpec(
            name="vasp_parse_elastic_eos",
            description="Parse elastic/EOS directory series for volume, energy, stress hints, and fitting input rows.",
            input_schema=object_schema({"workdir": {"type": "string"},
                                        "fit": {"enum": ["p3", "birchmurnaghan", "vinet"]}}, required=["workdir"]),
            handler=lambda arguments: _handlers["parse_elastic_eos_result"](
                Path(str(arguments["workdir"])).resolve(), fit=arguments.get("fit")
            ),
        ),
    ]


def settings_and_input_tools(_handlers) -> list[ToolSpec]:
    return [
        ToolSpec(
            name="vasp_validate_incar_profile",
            description="Validate INCAR settings against method profiles: static, relax, slab, adsorption, neb, dos, band, aimd, soc, or hse.",
            input_schema=object_schema(
                {
                    **vasp_neb_parser_schema_properties(_handlers),
                    "profile": {"type": "string"},
                    "runbook": {"type": "string"},
                    "require_runbook_profile": {"type": "boolean"},
                },
                required=["profile"],
            ),
            handler=_handlers["vasp_validate_incar_profile"],
            examples=(
                {"workdir": "D:/vasp/neb", "profile": "neb"},
                {
                    "backend": "remote",
                    "target": "yzw-cluster",
                    "remote_workdir": "/home/user/vasp/neb",
                    "profile": "neb",
                },
            ),
        ),
        ToolSpec(
            name="vasp_recovery_advice",
            description="检查结构优化是否卡住: 从 OSZICAR、OUTCAR、CONTCAR 查看弛豫电子步触顶、最大活动力、位移和原子映射。"
            "分段续跑时按用户顺序核对交接结构。可按离子步提取候选结构。Review relaxation progress, restart artifacts, force windows and declared contacts. "
            "compact=true locates NELM contacts, failed SCF steps and recent active force and atom motion. "
            "Use ionic_iterations to inspect specific completed OUTCAR force tables. "
            "指定 adsorbate_indices_1based 逐步查看吸附物与未选原子的最短距离、对应原子对和受力。复核迁移或脱附。 "
            "Without OUTCAR, step_review.oszicar locates the last segment's printed electronic N "
            "and footer lines; counts do not establish convergence or justify an ALGO change. "
            "Optional step_forecast checks an upper bound against separate local trajectories "
            "at the current ionic step. Advice does not modify or cancel jobs.",
            input_schema=object_schema({
                "workdir": {"type": "string"},
                "bonds": trajectory_bonds_schema(),
                "compact": {"type": "boolean"},
                "candidate_manifest_path": {
                    "type": "string", "minLength": 1,
                    "description": "Optional native adsorption manifest for mapping verified force rows back "
                                   "to original slab and adsorbate atoms. Relative to workdir.",
                },
                "candidate_iteration": {
                    "oneOf": [{"type": "integer", "minimum": 1}, {"const": "last_scf_converged"}],
                    "description": "指定离子步或用 last_scf_converged 取本段最后电子收敛的完整力表结构。"
                                   "Preview one explicitly SCF-converged force frame "
                                   "from workdir (not previous_workdir) as geometry only. No electronic restart.",
                },
                "previous_workdir": {
                    "type": "string", "minLength": 1,
                    "description": "Explicit preceding local run. Compare its CONTCAR to this POSCAR. "
                                   "Show the same requested step numbers separately in both runs; no pooled trends.",
                },
                "ionic_iterations": {
                    "type": "array", "minItems": 1, "maxItems": 24, "uniqueItems": True,
                    "items": {"type": "integer", "minimum": 1},
                    "description": "Printed ionic steps in the latest force window, or latest OSZICAR segment without OUTCAR.",
                },
                "include_static_recommendation": {
                    "type": "boolean",
                    "description": (
                        "Return static_recommendation, a read-only vasp_recommend_task_settings call "
                        "bound to the checked CONTCAR bytes, only for a verified local relaxation endpoint. "
                        "Supply the physical periodic axes before requesting a mesh preview. "
                        "Review static_input_review separately: for the same structure digest only, "
                        "merge selected method_option.incar_overrides into the preview overrides and "
                        "optionally use grid_option.preview_parameters instead of the new mesh. "
                        "Input declarations are not automatically inherited; confirm spin and occupation separately."
                    ),
                },
                "step_forecast": _step_forecast_schema(),
                "adsorbate_indices_1based": {
                    "type": "array", "items": {"type": "integer", "minimum": 1},
                    "uniqueItems": True,
                },
            }, required=["workdir"]),
            handler=lambda arguments: _handlers["vasp_recovery_advice"](
                Path(str(arguments["workdir"])).resolve(),
                compact=arguments.get("compact", False),
                candidate_iteration=arguments.get("candidate_iteration"),
                previous_workdir=arguments.get("previous_workdir"),
                ionic_iterations=arguments.get("ionic_iterations"),
                candidate_manifest_path=arguments.get("candidate_manifest_path"),
                include_static_recommendation=arguments.get("include_static_recommendation", False),
                step_forecast=arguments.get("step_forecast"),
                bonds=arguments.get("bonds"),
                adsorbate_indices_1based=arguments.get("adsorbate_indices_1based"),
            ),
        ),
        ToolSpec(
            name="vasp_task_family_matrix",
            description="Return the VASP task-family matrix: inputs, outputs, parser, acceptance, restart, and postprocess routes.",
            input_schema=object_schema({"task_family": {"type": "string"}}),
            handler=_handlers["vasp_task_family_matrix"],
        ),
        ToolSpec(
            name="vasp_recommend_task_settings",
            description="推荐 VASP 输入参数。支持 POSCAR 扩胞与超胞候选复用、中性缺陷空位和替位候选。保留周期方向与冻结原子。Recommend settings for review. Local preview_parameters carry the source path and digest. Supply the destination workdir. For remote structures, collect a matching local file first. For phonon, review displacement_review before reusing relaxation constraints.",
            input_schema=object_schema(
                {
                    "workdir": {"type": "string"},
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "task_family": {"type": "string"},
                    "system_type": {
                        "type": "string",
                        "description": "For a supported model specify slab or slab_adsorbate. Two periodic axes alone do not establish a support or a dipole correction.",
                    },
                    **_line_sampling_properties(),
                    **periodic_sampling_properties(),
                    **vasp_structure_selection_properties(),
                    "poscar_content": {
                        "type": "string", "maxLength": 8_000_000,
                        "description": "选中离子步重新推荐网格。Local relax/static only: reuse poscar_content, "
                        "recovery_frame and expected_structure_sha256 from geometry_candidate.preview.arguments "
                        "instead of structure_path. Confirm periodic_boundary_flags for a compilation preview.",
                    },
                    "recovery_frame": recovery_frame_schema(),
                    "supercell_matrix": _supercell_matrix(),
                    "defect_source": {
                        "type": "object", "additionalProperties": False,
                        "description": (
                            "Local relax/static from structure_build_defect (vacancy or substitution) or "
                            "structure_build_dopant. Supply the original parent_path and unchanged builder_receipt "
                            "instead of structure_path. Review zero-based modeling_source.source_indices after grouping. "
                            "Not a charge-state assignment."
                        ),
                        "required": ["parent_path", "builder_receipt"],
                        "properties": {
                            "parent_path": {"type": "string", "minLength": 1},
                            "builder_receipt": {"type": "object", "required": [
                                "builder_receipt_id", "operation", "parent_refs", "output_path",
                                "output_hash", "operation_parameters", "tool_backend",
                            ]},
                        },
                    },
                    "structure_path": {
                        "type": "string",
                        "description": "Relative to workdir. Remote selection must be POSCAR, CONTCAR, *.vasp or *.poscar in workdir. Omit for POSCAR.",
                    },
                    "method_profile": {"type": "string"},
                    "surface_axis": {"type": "string", "description": "Cartesian surface normal x, y or z. Review lattice alignment before use."},
                    "adsorbate_indices": {"type": "array", "items": {"type": "integer"}},
                    "slab_indices": {"type": "array", "items": {"type": "integer"}},
                    "atom_indices_index_base": {"type": "integer", "enum": [0, 1]},
                    "fixed_layer_count": {"type": "integer", "minimum": 1},
                    "evidence_mode": {"type": "string"},
                    "include_element_magmom": {
                        "type": "boolean",
                        "description": "Include a collinear MAGMOM candidate using the element table.",
                    },
                    "magnetic_order": {
                        "type": "object",
                        "description": "Specify site_groups, enumerate Wyckoff candidates, inherit mapped bulk moments or propagate AFM from bulk distances. For local static or DOS, relaxed_sites requires CONTCAR, expected_structure_sha256 and expected_source_outcar_sha256. It previews the final site projections as unscaled collinear seeds. SOC candidates omit INCAR overrides and require explicit vectors.",
                        "properties": {
                            "mode": {
                                "type": "string",
                                "enum": ["wyckoff", "inherit_bulk", "distance_afm", "site_groups", "relaxed_sites"],
                            },
                            "site_groups": {
                                "type": "array", "minItems": 1, "maxItems": 16,
                                "description": "Disjoint collinear spin groups in zero-based POSCAR order. Other sites start at zero.",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "symbol": {"type": "string", "minLength": 1},
                                        "indices": {
                                            "type": "array", "minItems": 1, "uniqueItems": True,
                                            "items": {"type": "integer", "minimum": 0},
                                        },
                                        "moment_mu_b": {"type": "number", "exclusiveMinimum": 0},
                                    },
                                    "required": ["symbol", "indices", "moment_mu_b"],
                                    "additionalProperties": False,
                                },
                            },
                            "group_moments": {
                                "type": "object",
                                "additionalProperties": {"type": "number", "exclusiveMinimum": 0},
                            },
                            "symprec_angstrom": {"type": "number", "exclusiveMinimum": 0},
                            "bulk_workdir": {
                                "type": "string",
                                "description": "Local bulk calculation or collected copy with matching structure and complete, electronically converged final collinear OUTCAR table.",
                            },
                            "expected_source_structure_sha256": {
                                "type": "string", "pattern": "^[0-9a-f]{64}$",
                                "description": "For inherit_bulk or distance_afm, bind the structure_sha256 from site_magnetization.",
                            },
                            "expected_source_outcar_sha256": {
                                "type": "string", "pattern": "^[0-9a-f]{64}$",
                                "description": "For relaxed_sites, bind diagnosis.outcar_summary.source_sha256. For inherit_bulk or distance_afm, bind the outcar_sha256 from site_magnetization.",
                            },
                            "bulk_site_map": {
                                "type": "array",
                                "items": {"type": ["integer", "null"], "minimum": 0},
                            },
                            "scale": {"type": "number", "exclusiveMinimum": 0},
                            "anchors": {
                                "type": "object",
                                "description": "For distance_afm, map each participating element to a positive-spin target atom index (zero-based).",
                                "additionalProperties": {"type": "integer", "minimum": 0},
                            },
                            "pair_tolerance_angstrom": {"type": "number", "exclusiveMinimum": 0},
                            "excluded_indices": {
                                "type": "array",
                                "items": {"type": "integer", "minimum": 0},
                                "uniqueItems": True,
                            },
                            "unmapped_moments": {
                                "type": "object",
                                "additionalProperties": {"type": "number"},
                            },
                        },
                        "required": ["mode"],
                        "additionalProperties": False,
                    },
                    "bare_slab_workdir": {
                        "type": "string",
                        "description": "For phonon, compare the bare slab POSCAR with the adsorbate system.",
                    },
                    "slab_match_distance_angstrom": {"type": "number", "exclusiveMinimum": 0},
                    "aimd_temperature_schedule": {
                        "type": "object",
                        "properties": {
                            "mode": {"type": "string", "enum": ["annealing", "equilibrium"]},
                            "initial_k": {"type": "number", "exclusiveMinimum": 0},
                            "final_k": {"type": "number", "exclusiveMinimum": 0},
                            "steps": {"type": "integer", "minimum": 1},
                            "time_step_fs": {"type": "number", "exclusiveMinimum": 0},
                            "output_interval": {"type": "integer", "minimum": 1},
                        },
                        "required": [
                            "mode",
                            "initial_k",
                            "steps",
                            "time_step_fs",
                            "output_interval",
                        ],
                        "additionalProperties": False,
                    },
                    "remote_root": {"type": "string", "minLength": 1},
                    "remote_fixture_mode": {"type": "string"},
                    "remote_max_file_bytes": {"type": "integer"},
                },
                required=["workdir"],
            ),
            handler=_handlers["vasp_recommend_task_settings"],
        ),
        ToolSpec(
            name="vasp_parameter_reason_coverage",
            description="Check critical VASP parameter reasons before submit. Pass task_family for special methods. Ordinary static or relaxation tasks can use INCAR inference.",
            input_schema=object_schema(
                {
                    "incar": {"type": "object"},
                    "task_family": {"type": "string"},
                    "parameter_reasons": {"type": "object"},
                    "_reasons": {"type": "object"},
                    "decision_refs": {"type": "object"},
                    "manual_reproduction_contract": {"type": "object"},
                },
                required=["incar"],
            ),
            handler=_handlers["vasp_parameter_reason_coverage"],
        ),
        ToolSpec(
            name="vasp_input_bundle_compile",
            description=(
                "Compile or preview a VASP input bundle for a task family: INCAR, KPOINTS, "
                "POSCAR, POTCAR, runbook, and checks. Preview reports source and planned "
                "structure hashes, never a submission handoff. Without explicit method controls, "
                "phonon uses finite differences and dos uses a regular grid. Inspect displacement_review. "
                "For DOS or band, check charge_density_review and required_inputs against rendered ICHARG. "
                "This tool does not transfer or verify CHGCAR or WAVECAR. "
                "An explicit role-grouped selective_dynamics_policy maps VASPKIT task 402 "
                "modes for selected atoms, layers, or heights, then verifies POSCAR flags. "
                "Writes publish complete new files exclusively, reuse identical bytes on retry, and reject conflicts. "
                "An interrupted write may leave complete files; retry the same request. "
                "defer_potcar creates an explicitly partial local bundle for a remote-only "
                "licensed POTCAR workflow; it does not return a submit handoff. This is not "
                "a multi-file transaction or execution approval."
            ),
            input_schema=object_schema(
                {
                    "workdir": {"type": "string"},
                    "task_family": {"type": "string"},
                    "project_root": {"type": "string", "minLength": 1},
                    "adsorption_batch": _adsorption_batch_schema(),
                    "clean_static_source": {
                        **object_schema({
                            "clean_search_root": {"type": "string", "minLength": 1},
                            "group_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                            "neutral": {"const": True},
                        }, required=["clean_search_root", "group_sha256"]),
                        "description": "Preview only. Recheck a missing clean single point from static_preview "
                                       "on vasp_real_adsorption_qualify. Set neutral only for an explicitly "
                                       "neutral bare slab with PAW electron count deferred. Never submit.",
                    },
                    "expected_batch_sha256": {
                        "type": "string", "pattern": "^[0-9a-f]{64}$",
                        "description": "Required for adsorption batch write. Pin the final reviewed preview including parameter reasons and destination.",
                    },
                    "poscar_path": {"type": "string"},
                    "poscar_content": {"type": "string"},
                    "recovery_frame": recovery_frame_schema(),
                    "supercell_source": object_schema({
                        "path": {"type": "string", "minLength": 1},
                        "source_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                        "output_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                        "parent_pbc": _periodic_boundary_schema(),
                        "scaling_matrix": _supercell_matrix(),
                    }, required=["path", "source_sha256", "output_sha256", "parent_pbc", "scaling_matrix"]),
                    "expected_structure_sha256": {
                        "type": "string", "pattern": "^[0-9a-f]{64}$",
                        "description": "Require the reviewed source digest before transforming the POSCAR. If the bound file is missing or changed, recover the reviewed file or review the new selection again.",
                    },
                    "expected_potcar_sha256": {
                        "type": "string", "pattern": "^(sha256:)?[0-9a-f]{64}$",
                        "description": (
                            "Require the exact local POTCAR bytes reviewed in potcar_order.potcar_sha256. "
                            "Use with a local POSCAR and POTCAR pair, not defer_potcar."
                        ),
                    },
                    "potcar_path": {
                        "type": "string",
                        "description": "Existing local POTCAR. Inline POSCAR previews verify species order, dataset endings and requested family or mapping without writing files or creating a submit handoff.",
                    },
                    "potcar_root": {
                        "type": "string",
                        "description": "Local library of <potential>/POTCAR files. Assemble in POSCAR order using the declared potential_family and optional potential_mapping.",
                    },
                    "kpoints_strategy": {"type": "string", "description": "Use kspacing with explicit incar_overrides.KSPACING (1/Angstrom) for local generation without KPOINTS. Omit kpoints, shift and vaspkit_kspacing."},
                    "periodic_boundary_flags": _periodic_boundary_schema(),
                    "expected_collinear_moments_mu_b": _expected_moments_schema(),
                    "shift": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                    },
                    "kpoints": {"type": "array", "items": {"type": "integer"}},
                    "expected_kpoints": {
                        "type": "object",
                        "description": "Expected generated mesh, centering and shift; for example mesh=[5,5,1], centering=Gamma, shift=[0,0,0]. A mismatch blocks publication even when VASPKIT exits zero.",
                    },
                    "prefer_vaspkit": {
                        "type": "boolean",
                        "description": "Prefer local VASPKIT for Gamma-only meshes and the configured PBE library. Project prepare enables this for backend=local.",
                    },
                    "vaspkit_kspacing": {
                        "type": "number",
                        "minimum": 0,
                        "description": "Generate KPOINTS with local VASPKIT task 102. Units: 2*pi/Angstrom; 0 is a single point. Set kpoints_strategy to gamma or monkhorst-pack and omit kpoints.",
                    },
                    "vaspkit_incar_template": {
                        "type": "string",
                        "pattern": "^[A-Z]{2,24}$",
                        "description": "Use the named local VASPKIT task 101 template, for example ST. Omit incar_overrides to use the native template as written.",
                    },
                    **_line_sampling_properties(),
                    "potential_family": {"type": "string"},
                    "potcar_labels": _potcar_labels_schema(),
                    "potential_mapping": {
                        "type": "object",
                        "additionalProperties": {"type": "string"},
                    },
                    "incar_overrides": {
                        "type": "object",
                        "description": "Supply finite MAGMOM values in POSCAR order, one per atom for collinear runs and three for SOC or noncollinear runs. Positive integer repeats such as 2*1.5 are accepted.",
                    },
                    "parameter_reasons": {
                        "type": "object",
                        "additionalProperties": {"type": "string"},
                        "description": "Chinese reason for every active INCAR value, required when writing. Key by tag.",
                    },
                    "vasp_version": {
                        "type": "string",
                        "description": "Known version of the target VASP executable, if observed.",
                    },
                    "defer_potcar": {
                        "type": "boolean",
                        "description": "Leave licensed POTCAR unmaterialized locally; the resulting bundle is partial and cannot be submitted until a remote POTCAR has been generated and verified.",
                    },
                    "selective_dynamics_policy": {
                        "type": "object",
                        "description": "Explicit zero-based role groups. Each atom must occur in exactly one group. Choose fixed (VASPKIT 402 mode 1), mobile, bottom_layers with layer_count (402 mode 2), or z_range with z_min/z_max (402 mode 3). Supports composite catalyst slabs, fixed nanoparticles, a separately controlled active site, and mobile adsorbates.",
                    },
                    "write": {"type": "boolean"},
                },
                required=["workdir", "task_family"],
            ),
            handler=lambda values: _handlers["vasp_input_bundle_compile"](
                {**values, "require_task_reasons": True}
            ),
        ),
        ToolSpec(
            name="vasp_materialize_input_bundle",
            description=(
                "Materialize an approved VASP input bundle into a new exact local or "
                "remote workdir with authorization and per-file SHA-256 readback."
                " Returns a receipt. Set record_manifest=true or supply manifest_path to save it."
            ),
            input_schema=object_schema(
                {
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "local_bundle_dir": {"type": "string"},
                    "remote_workdir": {"type": "string"},
                    "remote_root": {"type": "string"},
                    "record_manifest": {
                        "default": False,
                        "type": "boolean",
                        "description": "Write a separate local manifest; the project facade stores receipts in its task database instead.",
                    },
                    "manifest_path": {
                        "type": "string",
                        "description": "Local receipt path; defaults to local_bundle_dir/vasp_stage_manifest.json.",
                    },
                    "authorization_ticket": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                    "project_lease_path": {"type": "string"},
                    "lease_id": {"type": "string"},
                    "project_root": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 7200},
                    "resources": {"type": "object"},
                    "input_bundle_ref": {"type": "string"},
                    "input_bundle_manifest_ref": {"type": "string"},
                    "input_bundle_gate_ref": {"type": "string"},
                    "input_bundle_gate_status": {"type": "string"},
                },
                required=["local_bundle_dir", "remote_workdir"],
            ),
            handler=_handlers["vasp_materialize_input_bundle"],
        ),
        ToolSpec(
            name="vasp_kpoints_plan",
            description="Render a VASP KPOINTS plan for gamma, Monkhorst, line-mode, slab-2d, or wire-1d (requires periodic_boundary_flags).",
            input_schema=object_schema(
                {
                    "periodic_boundary_flags": _periodic_boundary_schema(),
                    "strategy": {"type": "string"},
                    "mesh": {"type": "array", "items": {"type": "integer"}},
                    "shift": {"type": "array", "items": {"type": "number"}},
                    **_line_sampling_properties(),
                },
                required=["strategy"],
            ),
            handler=_handlers["vasp_kpoints_plan"],
        ),
        ToolSpec(
            name="vasp_potcar_verify_order",
            description=(
                "Verify POSCAR element order against POTCAR VRHFIN/TITEL entries. "
                "Remote verification requires the same task directory and the exact filename POTCAR."
            ),
            input_schema=object_schema(
                {
                    "poscar_path": {"type": "string"},
                    "potcar_path": {"type": "string"},
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "remote_root": {"type": "string"},
                    "remote_fixture_mode": {"type": "string"},
                    "remote_max_file_bytes": {"type": "integer"},
                    "potential_family": {"type": "string"},
                    "potcar_labels": _potcar_labels_schema(),
                    "potential_mapping": {
                        "type": "object",
                        "additionalProperties": {"type": "string"},
                    },
                    "require_complete": {"type": "boolean"},
                },
                required=["poscar_path", "potcar_path"],
            ),
            handler=_handlers["vasp_potcar_verify_order"],
        ),
        ToolSpec(
            name="vasp_acceptance_by_family",
            description="Run family-specific VASP acceptance combining profile, input, output, parser, and postprocess readiness checks.",
            input_schema=object_schema(
                {
                    "workdir": {"type": "string"},
                    "input_directory": {"type": "string"},
                    "scientific_spec": {"type": "object"},
                    "task_family": {"type": "string"},
                    "runbook": {"type": "string"},
                    "profile": {"type": "string"},
                    "structure_package_ref": {"type": "string"},
                    "input_bundle_ref": {"type": "string"},
                    "method_profile_ref": {"type": "string"},
                    "reference_state_ref": {"type": "string"},
                    "convergence_gate_ref": {"type": "string"},
                    "convergence_gate_status": {"type": "string"},
                    "evidence_packet_ref": {"type": "string"},
                    "result_qualification_gate_ref": {"type": "string"},
                    "structure_package_summary": {"type": "object"},
                    "input_bundle_summary": {"type": "object"},
                },
                required=["workdir", "task_family"],
            ),
            handler=_handlers["vasp_acceptance_by_family"],
        ),
    ]


def _campaign_selection_properties() -> JsonDict:
    return {
        "manifest_path": {
            "type": "string",
            "description": (
                "UTF-8 CSV/TSV with a workdir column, or JSON list, tasks or task_dirs. "
                "Relative rows use the manifest directory. Check inventory_errors on partial results."
            ),
        },
        "project_root": {
            "type": "string",
            "description": "Discover up to 500 directories at depths 0 through 5 only when no list or manifest is supplied.",
        },
        "task_dirs": {
            "type": "array", "items": {"type": "string"},
            "description": "Relative to project_root, otherwise the manifest directory. An empty list disables discovery.",
        },
    }


def _surface_option(schema: JsonDict) -> JsonDict:
    """Second independent request, not another covered cell on the first slab."""
    properties = schema["properties"]
    series = {**properties["slab_adsorbate"]["oneOf"][1], "maxItems": 1}
    other = dict(schema, properties={**properties, "slab_adsorbate": series},
                 description="Other surface with its own clean slab and the same isolated reference. "
                             "Use one-element slab_adsorbate arrays on both sides. Difference is other minus first.")
    pair = {**series, "minItems": 2, "maxItems": 2}
    covered = properties["slab_adsorbate"]
    single, batch = covered["oneOf"]
    # Only a shared rational coefficient replaces the per-row integer counts.
    item = batch["items"]
    optional_count = dict(item, required=[k for k in item["required"] if k != "isolated_reference_units"])
    # Only absolute series accept row-local partitions. configuration_only
    # retains its shared partition and cannot silently ignore a per-task map.
    optional_count["properties"] = {
        **item["properties"],
        "substrate_indices_1based": {
            "type": "array", "items": {"type": "integer", "minimum": 1}, "minItems": 1, "uniqueItems": True,
            "description": "For endpoint_check without a manifest: this task's POSCAR substrate rows. "
                           "Bind both structure hashes. No original site label inferred.",
        },
    }
    optional_count["not"] = {"required": ["candidate_manifest_path", "substrate_indices_1based"]}
    return dict(schema, required=["task_id"], properties={
        **properties, "compare_surface": other,
        "slab_adsorbate": dict(covered, oneOf=[single, dict(batch, items=optional_count)]),
        "isolated_reference_units": {
            "oneOf": [properties["isolated_reference_units"], {
                "type": "string", "maxLength": 13, "pattern": "^[1-9][0-9]{0,5}/[1-9][0-9]{0,5}$",
            }],
            "description": "Units of the declared isolated cell per covered cell. A single analysis or site series "
                           "also accepts explicit positive rational text (e.g. 1/2); never infer or round. "
                           "For a shared fraction omit counts in all rows. No coverage increments or facet comparison.",
        },
        "clean_relaxation": {
            "type": "object",
            "description": "With one static clean_slab, supply its geometry source (another clean_slab "
                           "directory object). Preserve it when moving from read-only review to single analysis. Check "
                           "the static input and force frame. Never use the relaxation energy for subtraction.",
        },
        "clean_search_root": {
            "type": "string", "minLength": 1,
            "description": "With reference_review_only alone, inspect a local archive for possible covered, isolated, "
                           "relaxed and static records. For endpoint geometry only, supply endpoint_check and "
                           "periodic_boundary_flags together (a/b surface). With slab_adsorbate and substrate_indices_1based, screen a "
                           "root for clean-slab candidates by cell, initial sites, constraints and actual XML grid. "
                           "Depth 5; inspect first 24 run folders; never assign references automatically.",
        },
        "reference_review_only": {
            "const": True,
            "description": "Read one covered output and any available reference directories. No subtraction. "
                           "Optionally declare substrate_indices_1based to inspect the remaining atom counts. "
                           "Check existing records before proposing new calculations.",
        },
        "configuration_only": {
            "const": True,
            "description": "Two covered runs only, second minus first. Declare one shared method_profile_ref "
                           "(including sampling and potentials), structure_package_ref (same slab) and "
                           "reference_state_ref (same adsorbate unit). Provide both builder manifests or "
                           "substrate_indices_1based for the same ordered starting slab. Set coverage_known only "
                           "with evidence; bind each task's execution_evidence_ref, expected_atom_count and hashes. "
                           "Read rows[].energy_ev even if configuration_comparison.blockers withhold a difference. "
                           "Negative delta_ev_per_cell means the second covered cell is lower, not a site ranking. "
                           "Check site_interpretation and endpoint_summary before attributing final sites. "
                           "No reference energies read: missing_for_absolute lists omitted roles, not required jobs. "
                           "Only for absolute adsorption, reuse matching references and obtain any missing term.",
        },
        "substrate_indices_1based": {"type": "array", "items": {"type": "integer", "minimum": 1},
                                    "minItems": 1, "uniqueItems": True},
    }, allOf=[{"if": {"required": ["clean_relaxation"]},
               "then": {"required": ["clean_slab"], "properties": {"slab_adsorbate": {"type": "object"},
                                                                     "compare_surface": False}}},
              {"if": {"required": ["clean_search_root", "slab_adsorbate"]},
               "then": {"required": ["reference_review_only", "substrate_indices_1based"]}},
              {"if": {"required": ["isolated_reference_units"],
                      "properties": {"isolated_reference_units": {"type": "string"}}},
               "then": {"properties": {"slab_adsorbate": {"items": {"properties": {"isolated_reference_units": False}}},
                                       "compare_surface": False, "plot_basis": {"const": "task"}}},
               "else": {"properties": {"slab_adsorbate": {"items": {"required": ["isolated_reference_units"]}}}}}],
        oneOf=[
        {"required": schema["required"],
         "not": {"anyOf": [{"required": [key]} for key in (
             "configuration_only", "substrate_indices_1based", "reference_review_only"
         )]}},
        {"required": ["reference_review_only", "clean_search_root"],
         "properties": {key: False for key in sorted(properties.keys() | {
             "configuration_only", "compare_surface", "clean_relaxation", "substrate_indices_1based", "endpoint_check",
             "plot_basis",
         }) if key not in ("task_id", "endpoint_check", "periodic_boundary_flags")},
         "oneOf": [{"required": ["endpoint_check", "periodic_boundary_flags"]},
                   {"properties": {"endpoint_check": False, "periodic_boundary_flags": False}}]},
        {"required": ["reference_review_only", "slab_adsorbate"],
         "properties": {"slab_adsorbate": {"type": "object"}, "compare_surface": False,
                        "configuration_only": False, "endpoint_check": False, "plot_basis": False}},
        {"required": ["configuration_only", "slab_adsorbate", "periodic_boundary_flags", "method_profile_ref",
                      "structure_package_ref", "reference_state_ref"],
         "properties": {"slab_adsorbate": pair, "compare_surface": False, "isolated_reference_units": False,
                        "plot_basis": False}},
    ])


def execution_tools(_handlers) -> list[ToolSpec]:
    return [
        ToolSpec(
            name="vasp_real_adsorption_qualify",
            description=(
                "复核已算完的吸附能。只有吸附态目录时, reference_review_only 读取总能及还缺哪些吸附能参照, 不预设气相参考态。"
                "吸附结构缺裸面或气相参考时用 configuration_only 比较同基底同覆盖度的两构型能差, 不是绝对吸附能。"
                "用 endpoint_check 复核弛豫末态和位点重合, 不按初始标签排名。"
                "吸附位置不同的构型还需另核磁序变化, 不能把能差全归于位置。比较 CO 等多构型吸附能与覆盖度: "
                "顶位、桥位是否跑位或换位, 区分迁移、疑似解离和失去接触 (待查脱附)。"
                "Read VASP clean slab, isolated adsorbate and covered outputs; check hashes/convergence. "
                "Review adsorption site migration and average or incremental energies by coverage. "
                "用 compare_surface 比较不同晶面的归一化吸附能差。"
                "Keep expected_output_sha256 from each project vasp_adsorption_run. "
                "Geometry and electronic energies only, no automatic site ranking."
            ),
            input_schema=_surface_option(object_schema(
                {
                    "task_id": {"type": "string"},
                    "clean_slab": {"type": "object"},
                    "isolated_adsorbate": {"type": "object"},
                    "slab_adsorbate": {
                        "description": "单个已回收构型或共同参考态下的多构型吸附能对照。For a series provide "
                                       "adsorbed_faces and integer isolated_reference_units per task (omit counts "
                                       "with a shared top-level fraction), and top-level "
                                       "periodic_boundary_flags for the clean surface. No ranking.",
                        "oneOf": [{"type": "object"}, {
                            "type": "array", "minItems": 1, "maxItems": 32,
                            "items": object_schema({
                                "task_id": {"type": "string", "minLength": 1},
                                "run_label": {"const": "slab_adsorbate"},
                                "candidate_manifest_path": {
                                    "type": "string", "minLength": 1,
                                    "description": "Optional builder manifest relative to output_directory. "
                                                   "Label the initial site in CSV and plot after POSCAR matching; "
                                                   "not the relaxed occupation. ? means unverified or missing.",
                                },
                                "output_directory": {"type": "string", "minLength": 1},
                                "expected_contcar_sha256": {"type": "string"},
                                "expected_output_sha256": object_schema({
                                    name: {"type": "string", "pattern": "^[0-9a-fA-F]{64}$"}
                                    for name in ("OUTCAR", "vasprun.xml")
                                }, required=["OUTCAR", "vasprun.xml"]),
                                "expected_poscar_sha256": {"type": "string"},
                                "execution_evidence_ref": {"type": "string"},
                                "expected_atom_count": {"type": "integer", "minimum": 1},
                                "isolated_reference_units": {"type": "integer", "minimum": 1, "maximum": 1_000_000},
                                "adsorbed_faces": {"type": "integer", "enum": [1, 2]},
                                "coverage_known": {"type": "boolean"},
                                "structure_package_ref": {"type": "string", "minLength": 1},
                            }, required=["task_id", "output_directory", "run_label", "isolated_reference_units"]),
                        }],
                    },
                    "periodic_boundary_flags": _periodic_boundary_schema(),
                    "endpoint_check": object_schema({
                        "symprec_A": {
                            "type": "number", "exclusiveMinimum": 0,
                            "description": "Optional tolerance in angstrom for matching mapped, intact, contacting "
                                           "CONTCAR geometries under slab translations and proper rotations. "
                                           "Preserve adsorbate order. Advisory groups only, not site degeneracy.",
                        },
                        "same_order": {"const": True, "description": "Declare unchanged POSCAR to CONTCAR row order."},
                        "ranges": {
                            "type": "object", "minProperties": 1,
                            "description": "Array including configuration_only, a/b surface. Sorted pair keys, e.g. C-Cu, and lower/upper "
                                           "distance divided by ASE covalent radii sum, as in structure_adsorption_preflight. "
                                           "Bind POSCAR and CONTCAR hashes. Use candidate_manifest_path per run; "
                                           "Alternatively provide substrate_indices_1based per task (top-level for configuration_only) "
                                           "without a manifest for mapped geometry, not original labels.",
                            "additionalProperties": {
                                "type": "array", "minItems": 2, "maxItems": 2,
                                "items": {"type": "number", "minimum": 0},
                            },
                        },
                    }, required=["same_order", "ranges"]),
                    "plot_basis": {
                        "type": "string", "enum": ["task", "coverage"], "default": "task",
                        "description": "Series only: mean by task, or mean and incremental adsorption energy "
                                       "by isolated reference count per cell (coverage).",
                    },
                    "isolated_reference_units": {
                        "type": "integer", "minimum": 1, "maximum": 1_000_000,
                        "description": "Explicit number of isolated reference cells consumed per covered cell. "
                                       "Defaults to one; not inferred from composition or site labels.",
                    },
                    "reference_state_ref": {"type": "string"},
                    "method_profile_ref": {"type": "string"},
                    "structure_package_ref": {"type": "string"},
                    "vacuum_angstrom": {"type": "number", "minimum": 0},
                    "vacuum_minimum_angstrom": {"type": "number", "minimum": 0},
                    "coverage_known": {"type": "boolean"},
                    "kpoint_density_ok": {"type": "boolean"},
                    "force_threshold_ev_per_ang": {"type": "number", "exclusiveMinimum": 0, "default": 0.05},
                },
                required=[
                    "task_id",
                    "clean_slab",
                    "isolated_adsorbate",
                    "slab_adsorbate",
                ],
            )),
            handler=_handlers["vasp_real_adsorption_qualify"],
        ),
        ToolSpec(
            name="vasp_postprocess_route",
            description="Return required and optional postprocess steps for a VASP task family and current artifact set.",
            input_schema=object_schema(
                {
                    "workdir": {"type": "string"},
                    "task_family": {"type": "string"},
                },
                required=["workdir", "task_family"],
            ),
            handler=_handlers["vasp_postprocess_route"],
        ),
        ToolSpec(
            name="vasp_restart_plan",
            description="Generate a concrete VASP restart plan: restart mode, files to copy, INCAR edits, and blocked/missing artifacts.",
            input_schema=object_schema(
                {
                    "workdir": {"type": "string"},
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "task_family": {"type": "string"},
                    "target_workdir": {"type": "string"},
                    "remote_root": {"type": "string"},
                    "inspect_electronic_checkpoints": {
                        "type": "boolean",
                        "description": "Recheck remote checkpoint headers, hashes and dimensions using the observed snapshot path. No checkpoint content is transferred.",
                    },
                    "remote_fixture_mode": {"type": "string"},
                    "remote_max_file_bytes": {"type": "integer"},
                },
                required=["workdir"],
            ),
            handler=_handlers["vasp_restart_plan"],
        ),
        ToolSpec(
            name="vasp_task_dependency_dag_check",
            description="Check VASP task lineage including relax->static, static->postprocess and two distinct accepted NEB endpoints. Static preflight with no declared parent returns REVIEW. Acceptance still requires a verified parent.",
            input_schema=object_schema(
                {
                    "workdir": {"type": "string"},
                    "backend": {"type": "string"},
                    "task_family": {"type": "string"},
                    "stage": {"type": "string"},
                    "metadata_path": {"type": "string"},
                    "parent_workdir": {"type": "string"},
                    "parent_accepted": {"type": "boolean"},
                    "parent_acceptance_json": {
                        "type": "object",
                        "description": "Parent result with acceptance status. Identify a unique dependency by task_id, logical_task_id or source_workdir/workdir. Contradictions block reuse.",
                    },
                    "dependencies": {"type": "array", "items": {"type": "object"}},
                },
                required=["workdir"],
            ),
            handler=_handlers["vasp_task_dependency_dag_check"],
        ),
        ToolSpec(
            name="vasp_cost_queue_strategy",
            description="Estimate VASP task cost and queue strategy from atom count, KPOINTS, task family, and resource hints.",
            input_schema=object_schema(
                {
                    "workdir": {"type": "string"},
                    "backend": {"type": "string"},
                    "task_family": {"type": "string"},
                    "atom_count": {"type": "integer"},
                    "kpoints": {"type": "array", "items": {"type": "integer"}},
                    "kpoints_mesh": {"type": "array", "items": {"type": "integer"}},
                    "kpoint_mesh": {"type": "array", "items": {"type": "integer"}},
                    "resources": {"type": "object"},
                    "resource_assumption": {"type": "object"},
                    "resource_hints": {"type": "object"},
                    "target": {"type": "string"},
                    "remote_root": {"type": "string", "minLength": 1},
                    "remote_fixture_mode": {"type": "string"},
                    "remote_max_file_bytes": {"type": "integer"},
                    "scheduler_state": {"type": "string"},
                    "job_state": {"type": "string"},
                    "stage": {"type": "string"},
                },
                required=["workdir"],
            ),
            handler=_handlers["vasp_cost_queue_strategy"],
        ),
        ToolSpec(
            name="vasp_canonical_directory_check",
            description="Check canonical VASP task directory naming and duplicate logical-task branches under a campaign root.",
            input_schema=object_schema(
                {
                    "workdir": {"type": "string"},
                    "backend": {"type": "string"},
                    "campaign_root": {"type": "string"},
                    "task_family": {"type": "string", "description": "A static child may be laid out as <parent>/static."},
                    "logical_task_id": {"type": "string"},
                    "metadata_path": {"type": "string"},
                    "naming_policy": {"type": "string"},
                },
                required=["workdir"],
            ),
            handler=_handlers["vasp_canonical_directory_check"],
        ),
        ToolSpec(
            name="vasp_compute_task_audit",
            description="Merge structure, VASP, remote, postprocess, provenance, dependency DAG, cost, and canonical directory checks. Report task_family_source from request, metadata, INCAR or unspecified. Explicit stage takes priority over mode=preflight. Preflight applies to inputs only. Read handling_notices for POTCAR restrictions. Remote workdir identifies the original task.",
            input_schema=object_schema(
                {
                    "workdir": {"type": "string"},
                    "task_directories": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "maxItems": 32,
                        "uniqueItems": True,
                        "description": "Audit explicit local task directories under workdir and return one compact row per directory.",
                    },
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "remote_root": {"type": "string"},
                    "remote_fixture_mode": {"type": "string"},
                    "remote_max_file_bytes": {"type": "integer", "minimum": 1024},
                    "task_family": {"type": "string"},
                    "stage": {"type": "string"},
                    "mode": {"type": "string"},
                    "scheduler_state": {"type": "string"},
                    "profile": {"type": "string"},
                    "runbook": {"type": "string"},
                    "metadata_path": {"type": "string"},
                    "parent_workdir": {"type": "string"},
                    "parent_accepted": {"type": "boolean"},
                    "parent_acceptance_json": {
                        "type": "object",
                        "description": "Parent result with acceptance status. Identify a unique dependency by task_id, logical_task_id or source_workdir/workdir. Contradictions block reuse.",
                    },
                    "dependencies": {"type": "array", "items": {"type": "object"}},
                    "campaign_root": {"type": "string"},
                    "logical_task_id": {"type": "string"},
                    "naming_policy": {"type": "string"},
                    "resources": {"type": "object"},
                    "resource_assumption": {"type": "object"},
                    "resource_hints": {"type": "object"},
                    "kpoints": {"type": "array", "items": {"type": "integer"}},
                    "kpoints_mesh": {"type": "array", "items": {"type": "integer"}},
                    "kpoint_mesh": {"type": "array", "items": {"type": "integer"}},
                    "site_spec": {"type": "object"},
                    "structure_preflight": {"type": "boolean"},
                    "model_type": {"type": "string"},
                    "adsorbate_indices": {"type": "array", "items": {"type": "integer"}},
                    "slab_indices": {"type": "array", "items": {"type": "integer"}},
                    "fixed_layer_indices": {"type": "array", "items": {"type": "integer"}},
                    "selective_dynamics_policy": {"type": "object"},
                    "require_selective_dynamics": {"type": "boolean"},
                    "adsorbate_bond_pairs": {
                        "type": "array",
                        "items": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "minItems": 2,
                            "maxItems": 2,
                        },
                    },
                    "min_adsorbate_height": {"type": "number"},
                    "min_adsorbate_slab_distance": {"type": "number"},
                    "min_lateral_image_distance": {"type": "number"},
                    "min_vacuum_thickness": {"type": "number"},
                },
                required=["workdir"],
            ),
            handler=_handlers["vasp_compute_task_audit"],
        ),
        ToolSpec(
            name="classify_vasp_campaign",
            description=(
                "Classify VASP tasks with energy, ionic steps and signed ediffg. Local project_root "
                "scans static, relaxation and AIMD outputs. oszicar_last_electronic_iteration is "
                "the printed N at the last closed ionic footer; oszicar_pending_electronic_rows "
                "counts later DAV/RMM/CG/CGA rows, not a convergence verdict. For the last complete "
                "table compare active_max_force_ev_per_ang with a negative EDIFFG in magnitude. "
                "max_force_ev_per_ang includes fixed atoms. Incomplete or missing evidence cannot verify a force stop."
            ),
            input_schema=object_schema(
                {
                    **_campaign_selection_properties(),
                    "finish_policy": {"type": "object"},
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "remote_root": {"type": "string", "minLength": 1},
                    "remote_fixture_mode": {"type": "string"},
                    "remote_max_file_bytes": {"type": "integer"},
                    "fixture_squeue_stdout": {"type": "string"},
                    "include_scheduler_state": {"type": "boolean"},
                    "scheduler_timeout_seconds": {"type": "integer"},
                },
            ),
            handler=_handlers["classify_vasp_campaign"],
        ),
        ToolSpec(
            name="classify_vasp_campaign_dag",
            description="Classify a VASP campaign as a multi-stage workflow DAG such as relax->static->DOS/Bader/phonon/NEB.",
            input_schema=object_schema(
                {
                    **_campaign_selection_properties(),
                    "stage_rules": {"type": "array", "items": {"type": "object"}},
                    "finish_policy": {"type": "object"},
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "remote_root": {"type": "string", "minLength": 1},
                    "remote_fixture_mode": {"type": "string"},
                    "remote_max_file_bytes": {"type": "integer"},
                    "fixture_squeue_stdout": {"type": "string"},
                    "include_scheduler_state": {"type": "boolean"},
                    "scheduler_timeout_seconds": {"type": "integer"},
                },
            ),
            handler=_handlers["classify_vasp_campaign_dag"],
        ),
        ToolSpec(
            name="diagnose_vasp_stage_failure",
            description="Classify one VASP stage failure. Pass the matched scheduler state and remote_root for a remote run. Use workdir for the source and snapshot_workdir for local parser evidence. Incomplete snapshots are blocked.",
            input_schema=object_schema(
                {
                    "workdir": {"type": "string"},
                    "task_family": {"type": "string"},
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "remote_root": {"type": "string", "minLength": 1},
                    "remote_fixture_mode": {"type": "string"},
                    "remote_max_file_bytes": {"type": "integer"},
                    "scheduler_state": {"type": "string"},
                    "job_state": {"type": "string"},
                    "stage": {"type": "string"},
                },
                required=["workdir"],
            ),
            handler=_handlers["diagnose_vasp_stage_failure"],
        ),
        ToolSpec(
            name="monitor_vasp_campaign_readonly",
            description="Read-only VASP campaign monitor that merges queue, nodes, task classification, stage DAG, failures, and warnings.",
            input_schema=object_schema(
                {
                    **_campaign_selection_properties(),
                    "stage_rules": {"type": "array", "items": {"type": "object"}},
                    "finish_policy": {"type": "object"},
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "remote_root": {"type": "string", "minLength": 1},
                    "remote_fixture_mode": {"type": "string"},
                    "remote_max_file_bytes": {"type": "integer"},
                    "fixture_squeue_stdout": {"type": "string"},
                    "fixture_sinfo_stdout": {"type": "string"},
                    "include_scheduler_state": {"type": "boolean"},
                    "scheduler_timeout_seconds": {"type": "integer"},
                },
            ),
            handler=_handlers["monitor_vasp_campaign_readonly"],
        ),
        ToolSpec(
            name="preflight_vasp_submission_strategy",
            description="Read-only submission preflight that explains can_submit, blockers, warnings, selected node/partition, script edits, and evidence.",
            input_schema=object_schema(
                {
                    "workdir": {"type": "string"},
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "campaign_root": {"type": "string"},
                    "logical_task_id": {"type": "string"},
                    "task_family": {"type": "string"},
                    "parent_workdir": {"type": "string"},
                    "parent_accepted": {"type": "boolean"},
                    "dependencies": {"type": "array", "items": {"type": "object"}},
                    "naming_policy": {"type": "string"},
                    **vasp_submit_chain_schema_properties(_handlers),
                    "authorized_nodes": {"type": "array", "items": {"type": "string"}},
                    "partition_candidates": {"type": "array", "items": {"type": "string"}},
                    "resources": {"type": "object"},
                    "fixture_sinfo_stdout": {"type": "string"},
                    "fixture_squeue_stdout": {"type": "string"},
                    "remote_root": {"type": "string", "minLength": 1},
                    "remote_fixture_mode": {"type": "string"},
                    "remote_max_file_bytes": {"type": "integer"},
                },
                required=["workdir"],
            ),
            handler=_handlers["preflight_vasp_submission_strategy"],
        ),
        ToolSpec(
            name="prepare_vasp_restart",
            description="Prepare a VASP restart from CONTCAR/POSCAR, stderr class and INCAR overrides. dry_run=true takes priority over write. Remote fixtures are read-only. After an incomplete write receipt verify the source files before retrying.",
            input_schema=object_schema(
                {
                    "workdir": {"type": "string"},
                    "mode": {"type": "string"},
                    "dry_run": {"type": "boolean"},
                    "write": {"type": "boolean"},
                    "incar_overrides": {"type": "object"},
                    "scheduler_target": {"type": "string"},
                    "remote_root": {"type": "string"},
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "authorization_ticket": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                    "remote_fixture_mode": {"type": "string"},
                    "remote_max_file_bytes": {"type": "integer"},
                },
                required=["workdir"],
            ),
            handler=_handlers["prepare_vasp_restart"],
        ),
        ToolSpec(
            name="generate_potcar_default",
            description="Generate an ordered POTCAR from POSCAR element order and a configured local POTCAR root or remote VASPKIT profile, with verification.",
            input_schema=object_schema(
                {
                    "workdir": {"type": "string"},
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "remote_root": {"type": "string"},
                    "profile": {"type": "string"},
                    "potcar_root": {"type": "string"},
                    "project_root": {"type": "string"},
                    "project_lease_path": {"type": "string"},
                    "lease_id": {"type": "string"},
                    "project_operation": {"type": "string"},
                    "resources": {"type": "object"},
                    "potential_family": {"type": "string"},
                    "potential_mapping": {
                        "type": "object",
                        "additionalProperties": {"type": "string"},
                    },
                    "write": {"type": "boolean"},
                    "authorization_ticket": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                    "timeout_seconds": {"type": "integer"},
                    "remote_fixture_mode": {"type": "string"},
                    "remote_max_file_bytes": {"type": "integer"},
                },
                required=["workdir"],
            ),
            handler=_handlers["generate_potcar_default"],
        ),
        ToolSpec(
            name="submit_canonical_vasp_task",
            description="Delegate one locator/ref-bound VASP submission request to an injected test service or the signed default production factory.",
            input_schema=object_schema(
                vasp_submission_locator_schema_properties(_handlers),
                required=["request_id", "submission_locator", "submission_ref"],
            ),
            handler=_handlers["submit_canonical_vasp_task"],
        ),
        ToolSpec(
            name="remote_submit_canonical_vasp_task",
            description="Compatibility alias for the locator/ref-only VASP engine submission-service adapter.",
            input_schema=object_schema(
                vasp_submission_locator_schema_properties(_handlers),
                required=["request_id", "submission_locator", "submission_ref"],
            ),
            handler=_handlers["submit_canonical_vasp_task"],
        ),
        ToolSpec(
            name="vasp_remote_version_smoke",
            description="Run a short remote VASP module/executable availability smoke without submitting a job.",
            input_schema=object_schema(
                {
                    "target": {"type": "string"},
                    "module": {"type": "string"},
                    "executable": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300},
                }
            ),
            handler=_handlers["vasp_remote_version_smoke"],
        ),
    ]
