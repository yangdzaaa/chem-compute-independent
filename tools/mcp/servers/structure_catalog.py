"""Structure tool declarations; handlers are supplied by the existing service aggregator."""

from __future__ import annotations

from typing import Any

from chem_mcp_shared import JsonDict, ToolSpec, object_schema

from servers.adsorption_policy_schema import adsorption_policy_schema_properties

_FRAME = {
    "type": "integer",
    "description": "Required for multiple records. Zero-based, negative from end.",
}

_SLAB_CIF_SELECTION = {
    "frame": {**_FRAME, "description": (
        "CIF slab only. Zero-based structure slot (negative from end). Atom-site blocks "
        "retain their slots even when incomplete. Read cif_selection.frames first."
    )},
    "expected_source_sha256": {
        "type": "string", "pattern": "^[a-f0-9]{64}$",
        "description": "For a CIF slab, pin the reviewed cif_selection.source_sha256.",
    },
}

_COMPONENT = {
    "type": "integer",
    "minimum": 0,
    "description": "Optional zero-based connected component of the selected SDF/MOL record, in first-atom order. Retain the complete reaction record separately.",
}

_ASSEMBLY = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "frames": {"type": "array", "items": _FRAME},
        "reaction_smarts": {
            "type": "string",
            "minLength": 1,
            "description": "Fully mapped, balanced reaction SMARTS. Include all coproducts.",
        },
        "max_matches": {"type": "integer", "minimum": 1, "maximum": 1000, "default": 64},
        "coordination": object_schema(
            {
                "metal": {"type": "string", "pattern": "^[A-Z][a-z]?$"},
                "formal_charge": {"type": "integer"},
                "position_angstrom": {
                    "oneOf": [
                        {"const": "donor_centroid"},
                        {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 3,
                            "maxItems": 3,
                        },
                    ]
                },
                "donor_idx0": {
                    "type": "array",
                    "items": {"type": "integer", "minimum": 0},
                    "minItems": 1,
                    "uniqueItems": True,
                },
            },
            required=["metal", "formal_charge", "position_angstrom"],
        ),
    },
    "oneOf": [{"required": ["reaction_smarts"]}, {"required": ["coordination"]}],
}


def _clearance_properties() -> JsonDict:
    return {
        "min_adsorbate_height": {"type": "number"},
        "min_adsorbate_slab_distance": {"type": "number", "minimum": 0},
        "min_lateral_image_distance": {"type": "number", "minimum": 0},
        "min_vacuum_thickness": {"type": "number", "minimum": 0},
    }


def _fixed_layer_indices() -> JsonDict:
    return {
        "type": "array",
        "items": {"type": "integer"},
        "description": (
            "Zero-based fixed rows. An empty list explicitly requests no fixed rows. "
            "Omit to use the candidate manifest or leave this check unspecified."
        ),
    }


def _initial_frame_pbc() -> JsonDict:
    return {
        "type": "array", "items": {"type": "boolean"}, "minItems": 3, "maxItems": 3,
        "description": (
            "Explicit validation PBC, not inferred from the slab. With adsorption and a full "
            "mapped reference, merge initial_frame (initial, initial_hash, initial_atom_map) "
            "into a validation frame only when target order is DFT order. Zero-based "
            "initial_atom_map[DFT index] gives reference POSCAR row. Direct masks; "
            "initial_hash is not the file SHA. Supply ML atom_map separately."
        ),
    }


def _candidate_manifest() -> JsonDict:
    return {
        "type": "string",
        "description": "Path to adsorption_candidates.json. Match the exact POSCAR digest, or a full reference.path with mapped target_indices. Derive groups and fixed rows from the verified atom map. For SD sources, mapped_adsorbate.source_ctab_atoms links original atom labels to target rows.",
    }


def _structure_review_request_input_schema(
    _handlers: dict[str, Any], *, prepare: bool = False
) -> JsonDict:
    schema = object_schema(
        {
            "request_id": {"type": "string"},
            "invocation_kind": {"type": "string", "enum": ["manual", "pre_submit"]},
            "project_root": {"type": "string"},
            "review_subject_locator": {"type": "string"},
            "review_subject_ref": {
                "type": "object",
                "properties": {
                    "ref_id": {"type": "string"},
                    "ref_type": {"type": "string"},
                },
                "required": ["ref_id", "ref_type"],
                "additionalProperties": False,
            },
            "input_candidate_locator": {
                "type": "string",
                "description": "Candidate must match the reviewed cell, ordered atoms, coordinates and Direct masks.",
            },
            "input_candidate_ref": {
                "type": "object",
                "properties": {
                    "ref_id": {"type": "string"},
                    "ref_type": {"type": "string"},
                },
                "required": ["ref_id", "ref_type"],
                "additionalProperties": False,
            },
            "raw_source_locators": {"type": "array", "items": {"type": "string"}},
            "caller_claims": {
                "type": "object",
                "additionalProperties": {"type": "string"},
            },
            "expected_hashes": {
                "type": "object",
                "additionalProperties": {"type": "string"},
            },
        },
        required=["request_id", "invocation_kind", "project_root"],
    )
    if prepare:
        schema["properties"].update({
            "mode": {
                "type": "string",
                "enum": ["authority_review", "geometry_preview"],
                "default": "authority_review",
                "description": (
                    "Explicit manual geometry_preview reads one local VASP subject only. "
                    "Optional input_candidate_locator must match its ordered canonical geometry. "
                    "Use expected_hashes.review_subject and .input_candidate to pin the file bytes."
                ),
            },
            "preview_system_kind": {
                "type": "string",
                "enum": ["slab", "adsorption", "bulk", "generic", "defect"],
                "description": "Required only for geometry_preview. Sets the orthographic view basis.",
            },
        })
    return schema


def _structure_review_finalize_input_schema() -> JsonDict:
    from chem_compute_ops.codex_host_structure_reviewer import CodexHostStructureReviewOutput

    # The packet and its consumer must agree, including nested finding evidence.
    output = CodexHostStructureReviewOutput.model_json_schema()
    definitions = output.pop("$defs")
    schema = object_schema(
        {
            "project_root": {"type": "string"},
            "preparation_ref": {
                "type": "object",
                "properties": {
                    "ref_id": {"type": "string", "minLength": 1},
                    "ref_type": {"type": "string", "const": "vasp_structure_review_preparation"},
                },
                "required": ["ref_id", "ref_type"],
                "additionalProperties": False,
            },
            "reviewer_outputs": {
                "type": "array",
                "minItems": 3,
                "maxItems": 3,
                "items": output,
            },
        },
        required=["project_root", "preparation_ref", "reviewer_outputs"],
    )
    schema["$defs"] = definitions
    return schema


def tools(_handlers: dict[str, Any]) -> list[ToolSpec]:
    return [
        *source_tools(_handlers),
        *geometry_tools(_handlers),
        *molecule_tools(_handlers),
    ]


def source_tools(_handlers) -> list[ToolSpec]:
    return [
        ToolSpec(
            name="structure_profile",
            description="Return available structure preparation commands and Python libraries.",
            input_schema=object_schema({}),
            handler=_handlers["structure_profile"],
        ),
        ToolSpec(
            name="structure_python_probe",
            description="Check pymatgen.core.Structure and ase.Atoms imports and package versions in the main Python environment.",
            input_schema=object_schema(
                {"timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300}}
            ),
            handler=_handlers["structure_python_probe"],
        ),
        ToolSpec(
            name="structure_provider_catalog",
            description="List governed structure and molecule source providers with auth refs and evidence ceilings.",
            input_schema=object_schema({}),
            handler=_handlers["structure_provider_catalog"],
        ),
        ToolSpec(
            name="mp_status",
            description=(
                "Check Materials Project SDK, API key, network reachability, and live "
                "authentication independently."
            ),
            input_schema=object_schema({}),
            handler=_handlers["mp_status"],
        ),
        ToolSpec(
            name="mp_search",
            description=(
                "Search Materials Project by a chemical formula, chemical system, or "
                "comma-delimited Robocrystallographer keywords."
            ),
            input_schema=object_schema(
                {"query": {"type": "string", "minLength": 1}}, required=["query"]
            ),
            handler=_handlers["mp_search"],
        ),
        ToolSpec(
            name="mp_fetch",
            description=(
                "Fetch one Materials Project material by MP ID, formula, or chemical system."
            ),
            input_schema=object_schema(
                {"idx": {"type": "string", "minLength": 1}}, required=["idx"]
            ),
            handler=_handlers["mp_fetch"],
        ),
        ToolSpec(
            name="mp_fetch_many",
            description=(
                "Fetch by at most 100 comma-separated identifiers. Formulas and chemical "
                "systems may expand to many materials. Use explicit MP IDs for bounded batches."
            ),
            input_schema=object_schema(
                {
                    "str_idxs": {"type": "string", "minLength": 1},
                    "limit_one_per_chemsys": {"type": "boolean", "default": False},
                },
                required=["str_idxs"],
            ),
            handler=_handlers["mp_fetch_many"],
        ),
        ToolSpec(
            name="mp_fetch_all",
            description=(
                "Fetch the Materials Project summary collection with the official MP MCP "
                "metadata fields. Unfiltered, no paging. Use mp_fetch_many with explicit "
                "MP IDs for bounded batches."
            ),
            input_schema=object_schema({}),
            handler=_handlers["mp_fetch_all"],
        ),
        ToolSpec(
            name="mp_get_phase_diagram_from_elements",
            description=(
                "Get a Materials Project phase diagram for comma-separated elements, "
                "using one of the supported MP thermodynamic schemes."
            ),
            input_schema=object_schema(
                {
                    "elements": {"type": "string", "minLength": 1},
                    "thermo_type": {
                        "type": "string",
                        "enum": ["GGA_GGA+U", "GGA_GGA+U_R2SCAN", "R2SCAN"],
                        "default": "GGA_GGA+U_R2SCAN",
                    },
                },
                required=["elements"],
            ),
            handler=_handlers["mp_get_phase_diagram_from_elements"],
        ),
        ToolSpec(
            name="structure_resolve_source_record",
            description="Resolve one provider/record request and optionally save its structure file and provenance for local modeling handoff.",
            input_schema=object_schema(
                {
                    "provider_id": {"type": "string"},
                    "record_id": {"type": "string"},
                    "fixture": {"type": "object"},
                    "mode": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 120},
                    "write_source_artifact": {"type": "boolean"},
                    "source_artifact_dir": {"type": "string"},
                    "project_root": {"type": "string"},
                },
                required=["provider_id"],
            ),
            handler=_handlers["structure_resolve_source_record"],
        ),
        ToolSpec(
            name="structure_prepare_canonical_package",
            description="Build a bounded MCP structure handoff package with source artifact, canonical object, conversion receipt, lineage, and task-family gate refs.",
            input_schema=object_schema(
                {
                    "structure_path": {"type": "string"},
                    "source_record": {
                        "type": "object",
                        "description": "Use the original snapshot and matching source record, or {} for independent local input.",
                    },
                    "task_family": {"type": "string"},
                    "coordinate_basis": {
                        "type": "string",
                        "description": "Optional consistency check against POSCAR coordinates. Does not convert the basis.",
                    },
                    "charge": {"type": "integer"},
                    "spin_multiplicity": {"type": "integer"},
                },
                required=["source_record", "task_family"],
            ),
            handler=_handlers["structure_prepare_canonical_package"],
        ),
        ToolSpec(
            name="structure_review_vasp",
            description="Run the one-step authority-backed VASP dual-render review when the configured provider performs its own model calls.",
            input_schema=_structure_review_request_input_schema(_handlers),
            handler=_handlers["structure_review_vasp"],
        ),
        ToolSpec(
            name="structure_review_prepare_vasp",
            description=(
                "Prepare a project-bound VASP packet with three Codex reviewer prompts, schema, "
                "evidence bindings and PNG images. Only this packet can be finalized after independent "
                "reviews. Explicit manual geometry_preview returns two unsigned contact sheets and "
                "three-parser checks without preparing, persisting or approving a review."
            ),
            input_schema=_structure_review_request_input_schema(_handlers, prepare=True),
            handler=_handlers["structure_review_prepare_vasp"],
        ),
        ToolSpec(
            name="structure_review_finalize_vasp",
            description="Validate three Codex reviewer outputs against a project-bound prepared VASP review packet, persist signed authority evidence, and return the final fail-closed review receipt. This never authorizes execution or submission.",
            input_schema=_structure_review_finalize_input_schema(),
            handler=_handlers["structure_review_finalize_vasp"],
        ),
    ]


def geometry_tools(_handlers) -> list[ToolSpec]:
    return [
        ToolSpec(
            name="structure_convert_with_ase",
            description=(
                "Convert structures, select one frame, or concatenate trajectories using ASE. "
                "For XYZ use unambiguous charge and multiplicity and Angstrom coordinates. "
                "Keep labelled particle trajectories in ExtXYZ or ASE traj and verify identity_round_trip. "
                "For SDF/MOL use ExtXYZ to carry the complete selected SD record. Restore SDF only from unchanged records. "
                "XYZ/ExtXYZ to POSCAR groups elements by first appearance. Use atom_mapping for indices and POTCAR order. "
                "ASE traj to POSCAR preserves row order unless group_by_element is explicitly true. "
                "VASP Selective dynamics requires three explicit uppercase T/F flags per atom. "
                "Constrained frames require verified VASP, ExtXYZ or ASE traj readback. "
                "For incompatible component bases retain the source or use traj. "
                "CIF sites must be ordered and fully occupied."
            ),
            input_schema=object_schema(
                {
                    "input_path": {"type": "string"},
                    "append_input_paths": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "maxItems": 16,
                        "description": "Additional trajectories of the same format to concatenate in the supplied order. Selects all frames.",
                    },
                    "output_path": {"type": "string"},
                    "input_format": {"type": "string"},
                    "output_format": {"type": "string"},
                    "frame": {**_FRAME, "description": "Zero-based, negative from end. For multiple records supply frame or mlip_frame."},
                    "adsorption_periodic_review": {
                        **object_schema({
                            "adsorbate_indices": {"type": "array", "minItems": 1, "uniqueItems": True,
                                                  "items": {"type": "integer", "minimum": 0}},
                            "transform_review": {"type": "object"},
                        }, required=["adsorbate_indices", "transform_review"]),
                        "description": (
                            "POSCAR only. Pass zero-based guest indices and periodic_representation.transform_review "
                            "from structure_adsorption_preflight with xy_centering_policy=off. Export its whole-system "
                            "preview to a new project file, then repeat preflight. Review absolute origins and fields."
                        ),
                    },
                    "mlip_frame": {
                        **object_schema({
                            "output_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
                            "structure_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
                        }, required=["output_sha256", "structure_sha256"]),
                        "description": (
                            "Instead of frame, match a unique ASE .traj endpoint for VASP. Pin "
                            "mlip_relax_short.output_sha256 and the reviewed C proposal's structure_sha256 "
                            "from mlip_compare_model_agreement.abc.structures. Geometry and direct-axis "
                            "constraints only; no identity verdict, energies or electronic settings transferred."
                        ),
                    },
                    "group_by_element": {"type":"boolean", "description":"Only XYZ/ExtXYZ or ASE traj to VASP. Stable first-occurrence grouping. Confirm identical elements may share a potential before enabling."},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 600},
                },
                required=["input_path", "output_path"],
            ),
            handler=_handlers["structure_convert_with_ase"],
        ),
        ToolSpec(
            name="structure_build_bulk_with_ase",
            description=(
                "Create a small bulk crystal with ASE. For cubic Miller cuts request cubic=true "
                "to generate a conventional cubic cell instead of the default primitive cell."
            ),
            input_schema=object_schema(
                {
                    "symbol": {"type": "string"},
                    "crystalstructure": {"type": "string"},
                    "a": {"type": "number", "exclusiveMinimum": 0},
                    "cubic": {"type": "boolean", "default": False},
                    "output_path": {"type": "string"},
                    "output_format": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 600},
                },
                required=["symbol", "output_path"],
            ),
            handler=_handlers["structure_build_bulk_with_ase"],
        ),
        ToolSpec(
            name="structure_run_atomsk",
            description=(
                "Run local Atomsk in an existing absolute workdir. Declare new output files "
                "inside it (required for --create). Existing outputs and overwrite flags are "
                "rejected. Check diagnostics and read back the structure before reuse."
            ),
            input_schema=object_schema(
                {
                    "args": {"type": "array", "items": {"type": "string"}},
                    "workdir": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 600},
                    "expected_outputs": {
                        "type": "array", "items": {"type": "string", "minLength": 1},
                        "uniqueItems": True,
                        "description": "Distinct new, nonempty files under workdir.",
                    },
                },
                required=["workdir"],
            ),
            handler=_handlers["structure_run_atomsk"],
        ),
        ToolSpec(
            name="structure_run_packmol",
            description=(
                "Run Packmol with seekable stdin from stdin_text or args ['-i', filename]. "
                "Use an existing absolute workdir. Declare new expected outputs inside it."
            ),
            input_schema=object_schema(
                {
                    "args": {"type": "array", "items": {"type": "string"}},
                    "stdin_text": {"type": "string"},
                    "workdir": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 600},
                    "expected_outputs": {"type": "array", "items": {"type": "string"}},
                },
                required=["workdir"],
            ),
            handler=_handlers["structure_run_packmol"],
        ),
        ToolSpec(
            name="structure_adsorption_preflight",
            description=(
                "Validate adsorption POSCAR geometry, layout, flags and bonds without editing. "
                "Measure height along the c-positive surface normal after cutting at the largest "
                "periodic vacuum gap. Lateral repeat is the shortest same-atom a/b image distance."
                " Check declared contacts independently of observed reference contacts."
                " With a full reference, report mapped adsorption components (zero-based target "
                "rows, null for incomplete bond rules) or element count deltas (target minus "
                "reference) on a composition mismatch."
            ),
            input_schema=object_schema(
                {
                    **adsorption_policy_schema_properties(),
                    "candidate_manifest_path": _candidate_manifest(),
                    "initial_frame_pbc": _initial_frame_pbc(),
                    "adsorption": {"type": "object", "description": "Optional ASE metrics. Zero-based surface_indices, normal, layers, axis, site_A, ranges by sorted element pair (distance/radii sum), pair_ranges by sorted i-j, required_contacts as unique [adsorbate,slab] pairs, reference_coordinates. Supply fragments as ordered disjoint lists covering all adsorbate atoms for coadsorption. Review missing fragment partitions and uncontacted_fragments. molecule_count cannot exceed adsorbate atom count."},
                    "reference": {"type":"object","description":"Reference POSCAR/CONTCAR path and target_indices (zero-based target atom for each reference atom), optional clean_slab=true."},
                    "structure_path": {"type": "string"},
                    "potcar_path": {"type": "string"},
                    "adsorbate_indices": {"type": "array", "items": {"type": "integer"}},
                    "slab_indices": {"type": "array", "items": {"type": "integer"}},
                    "fixed_layer_indices": _fixed_layer_indices(),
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
                    **_clearance_properties(),
                },
                required=["structure_path"],
            ),
            handler=_handlers["structure_adsorption_preflight"],
        ),
        ToolSpec(
            name="structure_adsorption_batch_preflight",
            description="Run adsorption preflight over multiple POSCAR/CONTCAR structures with shared constraints.",
            input_schema=object_schema(
                {
                    **adsorption_policy_schema_properties(),
                    "candidate_manifest_path": _candidate_manifest(),
                    "initial_frame_pbc": _initial_frame_pbc(),
                    "adsorption": {"type": "object", "description": "Optional ASE metrics as for single preflight. fragments partitions adsorbate_indices by molecule. Positive symprec_A (optional positive slab_symprec_A) requests geometry groups within compatible roles, masks and records. Groups and skipped indices use original batch order. The same geometry may have both ok and review rows. Inspect endpoint_identity separately per row; grouping does not filter candidates or transfer energies."},
                    "fit_recheck": {
                        "type": "array", "minItems": 1, "items": {"type": "object"},
                        "description": (
                            "One template, adsorption.symprec_A and unique candidate_id (trimmed "
                            "nonempty string or nonnegative integer). Supply numeric rigid_A and "
                            "fitted_A Cartesian rows in adsorbate order. Optional source_poscar_sha256, "
                            "adsorbate_indices, adsorbate_symbols and, with a bound manifest, "
                            "source_atom_indices and record_sha256 must match this template. "
                            "Optional rigid_origin and fitted_origin: original, reconstructed or "
                            "unspecified (caller declarations only). Replay candidate_bindings by ID "
                            "with coordinates to check rigid_binding_sha256 and fitted_binding_sha256. "
                            "Set adsorption.preserve_adsorbate_order or proper_rotations_only to true "
                            "to forbid atom permutations or reflections. Rigid and fitted groups are "
                            "independent geometry diagnostics, not energy or identity evidence."
                        ),
                    },
                    "reference": {
                        "type": "object",
                        "description": (
                            "Shared reference path and target_indices (zero-based), optional clean_slab=true. "
                            "Alternatively with candidate_manifest_path and adsorption, paths_by_structure "
                            "maps each exact structure_paths string to its initial POSCAR path. Specify "
                            "same_order=true only for unchanged row order, or a shared target_indices. "
                            "For different orders, use {path, target_indices, candidate_id} per "
                            "exact structure path instead of shared order. IDs must be unique, "
                            "non-placeholder strings. Use each result's candidate_id with its initial_frame. "
                            "No fallback to shared path. Check each result's reference_path, endpoint_identity "
                            "and adsorption.fragment_contacts; geometry grouping cannot transfer labels. "
                            "Join initial candidate previews by candidate_manifest_sha256 and zero-based "
                            "manifest_index, never filtered row number. Narrow manifest_indices only to "
                            "matching preview entries. Review rows retain provenance, not clearance; "
                            "preview uses the initial POSCAR, not the endpoint."
                        ),
                        "properties": {
                            "paths_by_structure": {
                                "type": "object",
                                "additionalProperties": {
                                    "oneOf": [
                                        {"type": "string"},
                                        {
                                            "type": "object",
                                            "properties": {
                                                "path": {"type": "string"},
                                                "target_indices": {"type": "array", "items": {"type": "integer"}},
                                                "candidate_id": {"type": "string"},
                                            },
                                        },
                                    ],
                                },
                            },
                            "same_order": {"type": "boolean"},
                        },
                    },
                    "parent_review": {"type":"object","description":"Read-only parent evidence {parents:[{task_id,numerically_accepted,identity_valid,identity_review,original_species_status,retain_original_label,reconstruction,endpoint_identity}],cases:[{task_id,parent_task_id}]}. Optional endpoint_identity from preflight can veto but never grant acceptance. Require explicit numerical and identity acceptance. Unconfirmed species or raw donor ratios alone cannot qualify. Use empty structure_paths and adsorbate_indices to classify children only."},
                    "structure_paths": {"type": "array", "items": {"type": "string"}},
                    "potcar_path": {"type": "string"},
                    "adsorbate_indices": {"type": "array", "items": {"type": "integer"}},
                    "slab_indices": {"type": "array", "items": {"type": "integer"}},
                    **_clearance_properties(),
                    "require_selective_dynamics": {"type": "boolean"},
                    "fixed_layer_indices": _fixed_layer_indices(),
                    "selective_dynamics_policy": {"type": "object"},
                    "adsorbate_bond_pairs": {
                        "type": "array",
                        "items": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "minItems": 2,
                            "maxItems": 2,
                        },
                    },
                },
                required=["structure_paths"],
            ),
            handler=_handlers["structure_adsorption_batch_preflight"],
        ),
        ToolSpec(
            name="structure_remote_adsorption_batch_preflight",
            description="Check snapshot geometry with explicit atom groups. local_snapshot only reads local files and does not contact any remote target.",
            input_schema=object_schema(
                {
                    "target": {"type": "string"},
                    "workdirs": {"type": "array", "items": {"type": "string"}},
                    "structure_filename": {"type": "string"},
                    "remote_fixture_mode": {"enum": ["", "local_snapshot"], "type": "string"},
                    "remote_max_file_bytes": {"type": "integer", "minimum": 1024},
                    "task_family": {"type": "string"},
                    "model_type": {"type": "string"},
                    "adsorbate_indices": {"type": "array", "items": {"type": "integer"}},
                    "slab_indices": {"type": "array", "items": {"type": "integer"}},
                    **_clearance_properties(),
                    "require_selective_dynamics": {"type": "boolean"},
                    "fixed_layer_indices": {"type": "array", "items": {"type": "integer"}},
                    "selective_dynamics_policy": {"type": "object"},
                    "adsorbate_bond_pairs": {
                        "type": "array",
                        "items": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "minItems": 2,
                            "maxItems": 2,
                        },
                    },
                },
                required=["workdirs"],
            ),
            handler=_handlers["structure_remote_adsorption_batch_preflight"],
        ),
        ToolSpec(
            name="structure_build_slab",
            description=(
                "Cut a conventional bulk cell with ASE. Vacuum is in angstrom per side. "
                "Full freezes repeat by site. Partial component constraints block the cut. "
                "CIF sites must be ordered and fully occupied."
            ),
            input_schema=object_schema(
                {
                    **_SLAB_CIF_SELECTION,
                    "input_path": {"type": "string"},
                    "output_path": {"type": "string"},
                    "miller_index": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 3,
                        "maxItems": 3,
                        "not": {"const": [0, 0, 0]},
                    },
                    "layers": {"type": "integer", "minimum": 1},
                    "vacuum": {"type": "number", "exclusiveMinimum": 0},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 600},
                },
                required=["input_path", "output_path"],
            ),
            handler=_handlers["structure_build_slab"],
        ),
        ToolSpec(
            name="structure_build_adsorption_sites",
            description=(
                "Generate adsorption-site candidate POSCAR files from a slab POSCAR and an adsorbate "
                "XYZ, finite ExtXYZ, explicit-H 3D SDF/MOL or POSCAR. Select adsorbate_frame for multiple records. "
                "Repeated site types share one candidate. An explicit bottom_layers freeze_policy identifies slab layers along "
                "the periodic surface normal, writes Selective Dynamics, and verifies the final POSCAR. "
                "Automatic seeds use a periodic nearest bridge or local Voronoi hollow. For extended XYZ and SD records, "
                "v4 places the first atom over the site and the lowest atom at the requested normal height. "
                "Verify potcar_order and species_counts. Native repeated or empty POTCAR blocks require prior resolution. "
                "Use placement instead of site_types for a directed pose on source atoms or a removed vacancy site."
            ),
            input_schema=object_schema(
                {
                    "slab_path": {"type": "string"},
                    "adsorbate_path": {"type": "string"},
                    "adsorbate_frame": _FRAME,
                    "output_dir": {"type": "string"},
                    "site_types": {"type": "array", "items": {"type": "string"}, "description": "Automatic seeds: top, bridge, hollow (case insensitive)."},
                    "height": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "default": 1.8,
                        "description": "Angstrom. With placement, binding atom above site centroid along the local normal if local_frame is set, otherwise the c-positive surface normal.",
                    },
                    "placement": {
                        "type": "object",
                        "description": "Explicit site and rigid orientation. Omit site_types. Indices are zero-based in each original input.",
                        "properties": {
                            "azimuth_angles_deg": {
                                "type": "array", "minItems": 1, "maxItems": 72, "items": {"type": "number"},
                                "description": "Visit each requested rotation about the local outward normal, in order. Requires local_frame, molecule_tangent and direction=surface_normal. Compare the resulting manifest with structure_adsorption_batch_preflight using adsorption.symprec_A.",
                            },
                            "molecule_tangent": {
                                "type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "number"},
                                "description": "Input Cartesian vector projected perpendicular to molecule_axis; aligns with the frame tangent at zero azimuth. Supply with azimuth_angles_deg.",
                            },
                            "local_frame": {
                                "type": "object",
                                "description": "Optional curved wall or step on a periodic POSCAR. Three slab rows define origin (a site atom), tangent and facet; outward_hint selects the normal sign.",
                                "properties": {
                                    "frame_indices": {
                                        "type": "array",
                                        "minItems": 3,
                                        "maxItems": 3,
                                        "uniqueItems": True,
                                        "items": {"type": "integer", "minimum": 0},
                                    },
                                    "outward_hint": {
                                        "type": "array",
                                        "minItems": 3,
                                        "maxItems": 3,
                                        "items": {"type": "number"},
                                    },
                                },
                                "required": ["frame_indices", "outward_hint"],
                                "additionalProperties": False,
                            },
                            "vacancy_source": {
                                "type": "object", "additionalProperties": False,
                                "description": "Instead of site_indices: original parent POSCAR and vacancy receipt from structure_build_defect. Use its unchanged output as slab_path. Height starts at the removed atom, along the c-positive surface normal.",
                                "required": ["parent_path", "builder_receipt"],
                                "properties": {
                                    "parent_path": {"type": "string", "minLength": 1},
                                    "builder_receipt": {"type": "object", "required": [
                                        "builder_receipt_id", "operation", "parent_refs", "output_hash",
                                        "operation_parameters", "tool_backend",
                                    ]},
                                },
                            },
                            "site_indices": {
                                "type": "array",
                                "minItems": 1,
                                "maxItems": 4,
                                "uniqueItems": True,
                                "items": {"type": "integer", "minimum": 0},
                                "description": "Slab atoms defining top (1), bridge (2) or hollow (3 or 4).",
                            },
                            "molecule_index": {
                                "type": "integer",
                                "minimum": 0,
                                "description": "Binding atom in the input adsorbate.",
                            },
                            "molecule_axis": {
                                "type": "array",
                                "minItems": 3,
                                "maxItems": 3,
                                "items": {"type": "number"},
                                "description": "Nonzero Cartesian vector in the original molecule.",
                            },
                            "direction": {
                                "oneOf": [
                                    {"const": "surface_normal"},
                                    {
                                        "type": "array",
                                        "minItems": 3,
                                        "maxItems": 3,
                                        "items": {"type": "number"},
                                    },
                                ],
                                "description": "Target Cartesian vector or selected surface normal.",
                            },
                        },
                        "oneOf": [
                            {"required": ["site_indices"], "not": {"required": ["vacancy_source"]}},
                            {"required": ["vacancy_source"], "not": {"required": ["local_frame"]}},
                        ],
                        "required": [
                            "molecule_index",
                            "molecule_axis",
                            "direction",
                        ],
                        "additionalProperties": False,
                    },
                    "freeze_policy": {
                        "type": "object",
                        "oneOf": [
                            {
                                "properties": {"mode": {"const": "preserve"}},
                                "required": ["mode"],
                                "additionalProperties": False,
                            },
                            {
                                "properties": {
                                    "mode": {"const": "bottom_layers"},
                                    "layer_count": {"type": "integer", "minimum": 1},
                                    "layer_tolerance_angstrom": {
                                        "type": "number",
                                        "exclusiveMinimum": 0,
                                    },
                                },
                                "required": ["mode", "layer_count"],
                                "additionalProperties": False,
                            },
                        ],
                    },
                },
                required=["slab_path", "adsorbate_path", "output_dir"],
            ),
            handler=_handlers["structure_build_adsorption_sites"],
        ),
        ToolSpec(
            name="structure_build_interface",
            description="Stack matched a,b POSCAR slabs along the c-positive normal. Preserve representable Direct constraints. Gap in angstrom.",
            input_schema=object_schema(
                {
                    "film_path": {"type": "string"},
                    "substrate_path": {"type": "string"},
                    "output_path": {"type": "string"},
                    "gap": {"type": "number", "exclusiveMinimum": 0, "default": 2.5},
                },
                required=["film_path", "substrate_path", "output_path"],
            ),
            handler=_handlers["structure_build_interface"],
        ),
        ToolSpec(
            name="structure_build_defect",
            description="Build a vacancy, substitution, or interstitial defect POSCAR from a parent POSCAR.",
            input_schema=object_schema(
                {
                    "structure_path": {"type": "string"},
                    "output_path": {"type": "string"},
                    "defect_type": {"type": "string"},
                    "site_index": {"type": "integer"},
                    "dopant_symbol": {"type": "string"},
                    "interstitial_symbol": {"type": "string"},
                    "interstitial_frac": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                    },
                },
                required=["structure_path", "output_path", "defect_type"],
            ),
            handler=_handlers["structure_build_defect"],
        ),
        ToolSpec(
            name="structure_build_dopant",
            description="Build a substitutional dopant POSCAR at a selected atom index.",
            input_schema=object_schema(
                {
                    "structure_path": {"type": "string"},
                    "output_path": {"type": "string"},
                    "site_index": {"type": "integer"},
                    "dopant_symbol": {"type": "string"},
                },
                required=["structure_path", "output_path", "site_index", "dopant_symbol"],
            ),
            handler=_handlers["structure_build_dopant"],
        ),
        ToolSpec(
            name="structure_build_vacancy_interstitial",
            description="Build paired vacancy and interstitial POSCAR candidates from a parent POSCAR.",
            input_schema=object_schema(
                {
                    "structure_path": {"type": "string"},
                    "output_dir": {"type": "string"},
                    "vacancy_indices": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 0},
                        "minItems": 1,
                        "uniqueItems": True,
                    },
                    "interstitial_symbol": {"type": "string"},
                    "interstitial_frac": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                    },
                },
                required=["structure_path", "output_dir"],
            ),
            handler=_handlers["structure_build_vacancy_interstitial"],
        ),
        ToolSpec(
            name="structure_batch_generate_candidates",
            description=(
                "Generate task-family structure candidates and a manifest. A blocked slab cut "
                "returns no candidates and publishes no manifest."
            ),
            input_schema=object_schema(
                {
                    **_SLAB_CIF_SELECTION,
                    "structure_path": {"type": "string"},
                    "adsorbate_path": {"type": "string"},
                    "output_dir": {"type": "string"},
                    "task_family": {"type": "string"},
                },
                required=["structure_path", "output_dir", "task_family"],
            ),
            handler=_handlers["structure_batch_generate_candidates"],
        ),
        ToolSpec(
            name="structure_scientific_preflight_by_task_family",
            description="Dispatch task-family checks. Adsorption accepts explicit indices or constraint groups. Inspect thresholds_angstrom (family vacuum default 10 Å, direct 12 Å).",
            input_schema=object_schema(
                {
                    "candidate_manifest_path": _candidate_manifest(),
                    "adsorption": {"type": "object", "description": "Adsorption geometry options including model-specific normalized pair ranges."},
                    "reference": {"type": "object", "description": "For adsorption, supply path and target_indices in reference order."},
                    "task_family": {"type": "string"},
                    "structure_path": {"type": "string"},
                    "potcar_path": {"type": "string"},
                    "adsorbate_indices": {"type": "array", "items": {"type": "integer"}},
                    "slab_indices": {"type": "array", "items": {"type": "integer"}},
                    "fixed_layer_indices": {"type": "array", "items": {"type": "integer"}},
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
                    **_clearance_properties(),
                    "selective_dynamics_policy": {"type": "object"},
                    "parameters": {"type": "object"},
                    "resources": {"type": "object"},
                    "task_id": {"type": "string"},
                },
                required=["task_family", "structure_path"],
            ),
            handler=_handlers["structure_scientific_preflight_by_task_family"],
        ),
    ]


def molecule_tools(_handlers) -> list[ToolSpec]:
    return [
        ToolSpec(
            name="structure_from_smiles",
            description="Build an initial molecule from SMILES with RDKit. Writes XYZ/MOL/SDF; embed_3d=false produces a 2D layout, not an optimized 3D geometry.",
            input_schema=object_schema(
                {
                    "smiles": {"type": "string"},
                    "output_path": {"type": "string"},
                    "output_format": {"type": "string"},
                    "embed_3d": {"type": "boolean"},
                    "optimize": {"type": "boolean"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 600},
                },
                required=["smiles", "output_path"],
            ),
            handler=_handlers["structure_from_smiles"],
        ),
        ToolSpec(
            name="structure_from_pubchem",
            description="Resolve a unique PubChem name and embed its isomeric SMILES with RDKit. Return CID and source SMILES.",
            input_schema=object_schema(
                {
                    "query": {"type": "string", "minLength": 1},
                    "output_path": {"type": "string"},
                    "output_format": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 600},
                },
                required=["query", "output_path"],
            ),
            handler=_handlers["structure_from_pubchem"],
        ),
        ToolSpec(
            name="structure_conformer_search",
            description="Generate conformers from SMILES or one MOL/SDF molecule; write the lowest converged conformer under a single complete MMFF94/UFF force field. XYZ requires matching explicit-hydrogen SMILES atom order.",
            input_schema=object_schema(
                {
                    "smiles": {"type": "string"},
                    "input_path": {"type": "string"},
                    "output_path": {"type": "string"},
                    "frame": _FRAME,
                    "component_index": _COMPONENT,
                    "num_conformers": {"type": "integer", "minimum": 1, "maximum": 200},
                    "write_converged_sdf": {
                        "type": "boolean", "default": False,
                        "description": "Write all converged candidates to one .sdf in ascending force-field energy order. Retain original conformer IDs. Screening energies are not quantum Gibbs energies. "
                        "For a single molecule with a verified atom-order handoff, pass output_receipt.project_relative_path as source_path "
                        "and candidate_preview_parameters plus multiplicity and rmsd_angstrom to "
                        "visualization_molecular_analysis(operation=conformer_inputs).",
                    },
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 1200},
                },
                required=["output_path"],
            ),
            handler=_handlers["structure_conformer_search"],
        ),
        ToolSpec(
            name="structure_mmff_optimize",
            description="Optimize existing MOL/SDF coordinates without re-embedding, or build from SMILES, using MMFF94/UFF. XYZ input also requires SMILES in matching explicit-hydrogen atom order. Never overwrites an existing output.",
            input_schema=object_schema(
                {
                    "input_path": {"type": "string"},
                    "smiles": {"type": "string"},
                    "frame": _FRAME,
                    "component_index": _COMPONENT,
                    "output_path": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 600},
                },
                required=["output_path"],
            ),
            handler=_handlers["structure_mmff_optimize"],
        ),
        ToolSpec(
            name="structure_check_bond_lengths",
            description="Check declared 3D SDF/MOL bonds or infer neighbours from XYZ, ExtXYZ or POSCAR/CONTCAR using per-axis minimum images.",
            input_schema=object_schema(
                {
                    "structure_path": {"type": "string"},
                    "input_format": {"type": "string"},
                    "frame": _FRAME,
                    "min_bond_length": {"type": "number"},
                    "max_bond_length": {"type": "number"},
                },
                required=["structure_path"],
            ),
            handler=_handlers["structure_check_bond_lengths"],
        ),
        ToolSpec(
            name="structure_check_clashes",
            description="Check distinct atom pairs for short contacts in one XYZ, ExtXYZ, 3D SDF/MOL or POSCAR/CONTCAR record.",
            input_schema=object_schema(
                {
                    "structure_path": {"type": "string"},
                    "input_format": {"type": "string"},
                    "frame": _FRAME,
                    "min_distance": {"type": "number"},
                },
                required=["structure_path"],
            ),
            handler=_handlers["structure_check_clashes"],
        ),
        ToolSpec(
            name="structure_check_connectivity",
            description=(
                "Return declared SDF/MOL bonds or XYZ, ExtXYZ and POSCAR/CONTCAR distance-derived candidates "
                "and connected components. Inspect explicit frame state and parent indices in identity_record. "
                "Check SD charge, multiplicity, donor rows and declared_parent against source records. "
                "Distances do not establish chemical identity, charge, spin, tautomer, or a name."
            ),
            input_schema=object_schema(
                {
                    "structure_path": {"type": "string"},
                    "input_format": {"type": "string"},
                    "frame": _FRAME,
                },
                required=["structure_path"],
            ),
            handler=_handlers["structure_check_connectivity"],
        ),
        ToolSpec(
            name="structure_align_atom_order",
            description=(
                "Align two single-frame plain XYZ structures only when element labels determine a unique mapping, or "
                "when an explicit 0-based target atom_mapping is supplied."
            ),
            input_schema=object_schema(
                {
                    "reference_path": {"type": "string"},
                    "target_path": {"type": "string"},
                    "output_path": {"type": "string"},
                    "input_format": {"type": "string"},
                    "atom_mapping": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 0},
                        "description": (
                            "Optional explicit 0-based target source index for each reference "
                            "atom, in reference atom order."
                        ),
                    },
                },
                required=["reference_path", "target_path", "output_path"],
            ),
            handler=_handlers["structure_align_atom_order"],
        ),
        ToolSpec(
            name="structure_align_qst_endpoints",
            description=(
                "Align QST2/QST3 endpoint order. Repeated elements require an explicit "
                "0-based mapping for each endpoint. Plain XYZ endpoints must agree on explicitly declared charge and multiplicity."
            ),
            input_schema=object_schema(
                {
                    "reactant_path": {"type": "string"},
                    "product_path": {"type": "string"},
                    "ts_guess_path": {"type": "string"},
                    "output_dir": {"type": "string"},
                    "product_atom_mapping": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 0},
                        "description": (
                            "Optional 0-based product source indices in reactant atom order."
                        ),
                    },
                    "ts_guess_atom_mapping": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 0},
                        "description": (
                            "Optional 0-based TS guess source indices in reactant atom order."
                        ),
                    },
                },
                required=["reactant_path", "product_path", "output_dir"],
            ),
            handler=_handlers["structure_align_qst_endpoints"],
        ),
        ToolSpec(
            name="structure_extract_scan_endpoint",
            description=(
                "Extract one XYZ or ExtXYZ frame without rewriting its header or atom rows. "
                "Use an .extxyz output for extended fields or a cell. Zero-based, default -1 (last frame)."
            ),
            input_schema=object_schema(
                {
                    "trajectory_path": {"type": "string"},
                    "frame_index": {"type": "integer"},
                    "output_path": {"type": "string"},
                },
                required=["trajectory_path", "output_path"],
            ),
            handler=_handlers["structure_extract_scan_endpoint"],
        ),
        ToolSpec(
            name="structure_displace_along_imaginary_mode",
            description="Displace one plain XYZ frame by amplitude times supplied Cartesian vectors in angstrom.",
            input_schema=object_schema(
                {
                    "structure_path": {"type": "string"},
                    "mode_vectors": {
                        "type": "array",
                        "items": {
                            "type": "array",
                            "minItems": 3,
                            "maxItems": 3,
                            "items": {"type": "number"},
                        },
                    },
                    "amplitude": {"type": "number"},
                    "output_path": {"type": "string"},
                },
                required=["structure_path", "mode_vectors", "output_path"],
            ),
            handler=_handlers["structure_displace_along_imaginary_mode"],
        ),
        ToolSpec(
            name="structure_build_reaction_complex",
            description="Translate XYZ fragments, use periodic_search for a two-fragment rigid search, or use assembly for balanced reaction SMARTS or declared coordination from SDF/MOL to new SDF. Coordination returns unrelaxed geometry and coordination_energy.status=not_evaluated.",
            input_schema=object_schema(
                {
                    "fragment_paths": {"type": "array", "items": {"type": "string"}},
                    "assembly": _ASSEMBLY,
                    "separation": {"type": "number"},
                    "periodic_search": {
                        "type": "object",
                        "description": "slab_path (right-handed VASP), site_depth_A, axes [[anchor,tip],[anchor,tip]] (zero-based), heights_A, tilt_deg, seed, budget per cell, minimum_A {fragment,image,surface,vacuum}, optional jitter_A, jitter_start and repeat [nx,ny,1]. Select frames for either multi-record input.",
                        "properties": {
                            "frames": {
                                "type": "array",
                                "minItems": 2,
                                "maxItems": 2,
                                "items": {"type": ["integer", "null"]},
                            }
                        },
                    },
                    "output_path": {"type": "string"},
                },
                required=["fragment_paths", "output_path"],
            ),
            handler=_handlers["structure_build_reaction_complex"],
        ),
        ToolSpec(
            name="structure_build_surface_adsorbate",
            description="For plain XYZ slabs use nearest top-layer neighbours without periodic images. For POSCAR use the periodic builder. Select one finite XYZ/ExtXYZ or explicit-H 3D SDF/MOL adsorbate record.",
            input_schema=object_schema(
                {
                    "slab_path": {"type": "string"},
                    "adsorbate_path": {"type": "string"},
                    "adsorbate_frame": _FRAME,
                    "output_dir": {"type": "string"},
                    "site_types": {"type": "array", "items": {"type": "string"}},
                    "height": {"type": "number", "exclusiveMinimum": 0},
                },
                required=["slab_path", "adsorbate_path", "output_dir"],
            ),
            handler=_handlers["structure_build_surface_adsorbate"],
        ),
    ]
