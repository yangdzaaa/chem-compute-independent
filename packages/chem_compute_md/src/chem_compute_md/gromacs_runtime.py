from __future__ import annotations

import hashlib
import posixpath
import re
import shutil
import tempfile
import uuid
from pathlib import Path, PurePosixPath

from chem_compute_core.execution_mode import (
    ExecutionMode,
    active_execution_mode,
    configured_execution_mode,
    normalize_execution_mode,
)
from chem_compute_core.project_runtime_ports import (
    authorization_record_execution,
    build_remote_log_tail_command,
    decode_remote_log_tails,
    parse_sacct_jobs,
    record_job_execution,
    record_project_execution,
    run_process,
    run_remote_process,
    validate_authorization_ticket_scope,
    validate_project_lease_scope,
)
from chem_compute_core.runtime_support import (
    B_DRIVE_MAIN_PYTHON,
    REMOTE_PROJECT_ROOT,
    JsonDict,
    ToolSpec,
    normalize_remote_target,
    object_schema,
    optional_string,
    quote_linux,
    quote_linux_args,
    read_audit_text,
)

from chem_compute_md.gromacs_commands import (
    _gromacs_analysis_command as _gromacs_analysis_command,
)
from chem_compute_md.gromacs_commands import (
    _gromacs_submit_command as _gromacs_submit_command,
)
from chem_compute_md.gromacs_output_observation import (
    _gromacs_analysis_input_identity as _gromacs_analysis_input_identity,
)
from chem_compute_md.gromacs_output_observation import (
    _gromacs_scientific_warnings as _gromacs_scientific_warnings,
)
from chem_compute_md.gromacs_output_observation import (
    _parse_gromacs_artifact_manifest as _parse_gromacs_artifact_manifest,
)
from chem_compute_md.gromacs_output_observation import (
    _parse_job_id as _parse_job_id,
)
from chem_compute_md.gromacs_request_plan import (
    _JOB_ID_RE as _JOB_ID_RE,
)
from chem_compute_md.gromacs_request_plan import (
    _SAFE_BASENAME_RE as _SAFE_BASENAME_RE,
)
from chem_compute_md.gromacs_request_plan import (
    _SAFE_MODULE_RE as _SAFE_MODULE_RE,
)
from chem_compute_md.gromacs_request_plan import (
    GROMACS_ANALYSIS_KINDS as GROMACS_ANALYSIS_KINDS,
)
from chem_compute_md.gromacs_request_plan import (
    GROMACS_ANALYSIS_SOURCE_SUFFIXES as GROMACS_ANALYSIS_SOURCE_SUFFIXES,
)
from chem_compute_md.gromacs_request_plan import (
    GROMACS_DEFAULT_ARTIFACTS as GROMACS_DEFAULT_ARTIFACTS,
)
from chem_compute_md.gromacs_request_plan import (
    GROMACS_MAX_CPUS as GROMACS_MAX_CPUS,
)
from chem_compute_md.gromacs_request_plan import (
    GROMACS_MAX_NODES as GROMACS_MAX_NODES,
)
from chem_compute_md.gromacs_request_plan import (
    GROMACS_MAX_WALLTIME_SECONDS as GROMACS_MAX_WALLTIME_SECONDS,
)
from chem_compute_md.gromacs_request_plan import (
    _declared_ssh_hosts as _declared_ssh_hosts,
)
from chem_compute_md.gromacs_request_plan import (
    _gromacs_remote_path as _gromacs_remote_path,
)
from chem_compute_md.gromacs_request_plan import (
    _gromacs_resource_scope as _gromacs_resource_scope,
)
from chem_compute_md.gromacs_request_plan import (
    _gromacs_resources as _gromacs_resources,
)
from chem_compute_md.gromacs_request_plan import (
    _gromacs_run_plan as _gromacs_run_plan,
)
from chem_compute_md.gromacs_request_plan import (
    _positive_resource as _positive_resource,
)
from chem_compute_md.gromacs_request_plan import (
    _remote_path_has_control_characters as _remote_path_has_control_characters,
)
from chem_compute_md.gromacs_request_plan import (
    _walltime_seconds as _walltime_seconds,
)
from chem_compute_md.gromacs_request_plan import lammps_run_plan
from chem_compute_md.msd_profile import GromacsMsdParameters, supported_gromacs_msd_version
from chem_compute_md.rdf_profile import GromacsRdfParameters

MAIN_PYTHON = str(B_DRIVE_MAIN_PYTHON)


def tools() -> list[ToolSpec]:
    from pydantic import TypeAdapter

    from chem_compute_md.openmm_msd import MolecularMSD
    from chem_compute_md.openmm_run import DistanceUmbrella, OpenMMProtocol
    from chem_compute_md.plumed_input import PlumedProtocol, PlumedSurfaceProtocol, RestraintWindow
    from chem_compute_md.water_topology import MODELS

    plumed_schema = TypeAdapter(PlumedProtocol | PlumedSurfaceProtocol).json_schema()
    plumed_definitions = plumed_schema.pop("$defs")
    slurm_resources = {
        "type": "object",
        "description": (
            "Use walltime or time in sbatch format. 05:00 means five minutes, "
            "05:00:00 means five hours. The plan rounds up to whole minutes. "
            "Set exclusive=true for an exclusive node allocation with the specified CPU count."
        ),
        "properties": {"exclusive": {"type": "boolean"}},
    }
    return [
        ToolSpec(
            name="md_engine_profile",
            description="Return audited MD engine availability for OpenMM, GROMACS, LAMMPS, and CP2K.",
            input_schema=object_schema({}),
            handler=md_engine_profile,
        ),
        ToolSpec(
            name="md_engine_openmm_probe",
            description="Probe local OpenMM import and version in the audited main Python environment.",
            input_schema=object_schema(
                {"timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300}}
            ),
            handler=md_engine_openmm_probe,
        ),
        ToolSpec(
            name="md_engine_plumed_plan",
            description="Render PLUMED one- or two-CV restraint windows or well-tempered metadynamics and matching md_analysis_bias arguments. For two-CV METAD, optionally check a restart against the original protocol and HILLS history.",
            input_schema={
                **object_schema({"protocol": plumed_schema}, required=["protocol"]),
                "$defs": plumed_definitions,
            },
            handler=md_engine_plumed_plan,
        ),
        ToolSpec(
            name="md_engine_openmm_run",
            description=(
                "Run or resume local OpenMM EM/NVT/NPT/production from single-frame GRO/TOP or AMBER "
                "INPCRD/RST7 with PRMTOP/PARM7. Preview checks topology and protocol. "
                "Execute commits seed-specific TRR, thermo and checkpoint segments below "
                "CHEM_COMPUTE_EVIDENCE_ROOT. Optional orthorhombic distance umbrella windows "
                "feed md_analysis_bias. Keep bias_window.openmm_source with the ordered "
                "segments, seed and restraint. Use distinct seeds for independent replicas. "
                "Keep each replica's interface_inputs.openmm_binding for md_analysis_interface. "
                "Complete unbiased runs with verified parents also return thermo_inputs for md_analysis_energy_table. "
                "For a single unfinished unbiased run, max_segments=0 can recover progress_thermo_inputs for read-only temperature windows. "
                "Export final structures and bind explicit atomic numbers with export_final_frame. "
                "只读重开 OpenMM 续段: use reopen_inputs unchanged, or reopen with final directory."
            ),
            input_schema=object_schema(
                {
                    "coordinate": {"type": "string"},
                    "topology": {"type": "string"},
                    "output_dir": {"type": "string"},
                    "seeds": {"type": "array", "minItems": 1, "maxItems": 8, "items": {"type": "integer"}},
                    "protocol": OpenMMProtocol.model_json_schema(),
                    "reopen": object_schema({
                        "output_dir": {"type": "string", "minLength": 1},
                        "coordinate": {"type": "string", "minLength": 1},
                        "topology": {"type": "string", "minLength": 1},
                        "parent_dirs": {"type": "array", "minItems": 1, "maxItems": 255,
                                        "items": {"type": "string", "minLength": 1}},
                    }, required=["output_dir"]) | {
                        "description": "Read-only single-seed extension recovery. Supply only this "
                        "object. Final output_dir alone lists missing evidence; add original "
                        "coordinate, topology and parent_dirs (original first, excluding final) "
                        "to verify the chain and recover thermo_inputs. Never propagates."
                    },
                    "msd_handoff": MolecularMSD.model_json_schema() | {
                        "description": "Unbiased GRO/TOP only. Resolve one molecule type to compact mass and bond blocks. Pass analysis_inputs to md_analysis_interface for molecular COM self MSD after completion. With fit_ps and verified complete chains, optionally shallow-merge msd_block_review.overrides into analysis_inputs for within-block slope diagnostics, not diffusion qualification. During production, progress_msd_inputs is available once all verified seeds have the same frame count and at least one full block. Pass the returned resume_state with the next inputs. max_segments=0 recovers existing runs without propagation."
                    },
                    "distance_umbrella": DistanceUmbrella.model_json_schema(),
                    "distance_umbrella_grid": object_schema({
                        "distance_pair": {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "integer", "minimum": 0}},
                        "edges_nm": {"type": "array", "minItems": 2, "maxItems": 10001, "items": {"type": "number", "minimum": 0}},
                        "windows": {"type": "array", "minItems": 2, "maxItems": 8, "items": RestraintWindow.model_json_schema()},
                    }, required=["distance_pair", "edges_nm", "windows"]) | {"description": "Alternative to distance_umbrella. Increasing centers in nm, k in kJ/mol/nm². One seed per window, repeat the whole ordered grid for each replica. Once complete, pass analysis_inputs to md_analysis_bias for production overlap checks; verify equilibration separately."},
                    "charge_audit": object_schema({
                        "source_ref": {"type": "string", "minLength": 1},
                        "tolerance_e": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
                        "atoms": {
                            "type": "array", "minItems": 1, "maxItems": 4096,
                            "items": object_schema({
                                "index": {"type": "integer", "minimum": 0},
                                "name": {"type": "string", "minLength": 1},
                                "charge_e": {"type": "number"},
                            }, required=["index", "name", "charge_e"]),
                        },
                    }, required=["source_ref", "atoms"]),
                    "extend_from": object_schema({
                        "history": {
                            "type": "array", "minItems": 1, "maxItems": 254,
                            "items": object_schema({
                                "output_dir": {"type": "string", "minLength": 1},
                                "checkpoint_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                            }, required=["output_dir", "checkpoint_sha256"]),
                            "description": "All prior extension directories and final checkpoint "
                            "pins in chronological order. Copy next_extend_from unchanged.",
                        },
                        "output_dir": {"type": "string", "minLength": 1},
                        "checkpoint_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                    }, required=["output_dir", "checkpoint_sha256"]) | {
                        "description": (
                            "延长已完成的 OpenMM 生产一段。Pin original output_dir and "
                            "checkpoint_chain.last_checkpoint_sha256, keep original protocol and "
                            "one unbiased seed, use a new output_dir. Preview verifies parent; "
                            "execute with max_segments=1 adds one segment, 0 verifies the branch. "
                            "Use next_extend_from to continue a branch; no snapshot restart. "
                            "No in-place exports, current, advance_seeds or msd_handoff. Combined "
                            "interface_inputs and thermo_inputs; not a separate replica."
                        )
                    },
                    "advance_seeds": {
                        "type": "array", "minItems": 1, "maxItems": 8, "uniqueItems": True,
                        "items": {"type": "integer", "minimum": 1},
                        "description": "Only start or continue these seeds. Verify the rest without writing. Keep seeds in original grid order. Requires positive max_segments with both final exports disabled.",
                    },
                    "max_segments": {
                        "type": "integer", "minimum": 0, "maximum": 8, "default": 1,
                        "description": (
                            "Maximum new production segments per seed within the original target. "
                            "Not an extension: production_steps is part of checkpoint identity. "
                            "With execute=true, zero only verifies committed checkpoints and recovers analysis inputs; no propagation. Only explicit export_verified_gro can write a separate GRO. "
                            "Check checkpoint_chain.barostat for pressure proposal timing after a "
                            "restart. Verified hashes do not imply bitwise continuation."
                        ),
                    },
                    "export_verified_gro": object_schema({
                        "directory": {"type": "string", "minLength": 1},
                        "pin": object_schema({
                            "step": {"type": "integer", "minimum": 1},
                            "checkpoint_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                            "trajectory_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                        }, required=["step", "checkpoint_sha256", "trajectory_sha256"]),
                    }, required=["directory", "pin"]) | {
                        "description": "已延长的 OpenMM 末帧导出给 GROMACS 新计算。Add to verified "
                        "GRO/TOP extension reopen_inputs with gro_export_pin and a separate existing "
                        "directory. Writes one new GRO only, no propagation or overwrite. Not a restart."
                    },
                    "export_final_gro": {
                        "type": "boolean", "default": False,
                        "description": "GRO/TOP only. Export verified final coordinates, box and checkpoint leapfrog velocities with TOP names for new inputs, not restart. New OpenMM runs reinitialize velocities. Requires positive max_segments without advance_seeds.",
                    },
                    "export_final_frame": {
                        "type": "boolean", "default": False,
                        "description": "On completion export each verified final TRR geometry as periodic ExtXYZ (angstrom) in topology order. Requires explicit atomic numbers and ASE. No velocities or energy/force labels.",
                    },
                    "execute": {"type": "boolean", "default": False},
                },
            ) | {"oneOf": [
                {"required": ["coordinate", "topology", "output_dir", "seeds", "protocol"],
                 "not": {"required": ["reopen"]}},
                {"required": ["reopen"], "maxProperties": 1},
            ]},
            handler=md_engine_openmm_run,
        ),
        ToolSpec(
            name="md_engine_water_topology",
            description=(
                "Prepare standalone GRO/TOP for a new rigid pure-water start only. "
                "Requires an explicitly known OpenMM model, not inferred from coordinates. "
                "Preview by default; execute writes a new evidence directory and returns "
                "preflight_inputs for md_system_preflight. No MD or restart."
            ),
            input_schema=object_schema(
                {
                    "coordinate": {
                        "type": "string", "minLength": 1,
                        "description": "Single orthorhombic GRO (8.3 nm), SOL/HOH/WAT in OW HW1 HW2 or O H1 H2 order. Minimum-image OH and HH distances must match within 0.002 nm.",
                    },
                    "model": {"type": "string", "enum": list(MODELS)},
                    "discard_velocities": {
                        "type": "boolean", "default": False,
                        "description": "Required true if velocities are present. Output positions only.",
                    },
                    "destination": {
                        "type": "string", "minLength": 1,
                        "description": "New directory name directly under CHEM_COMPUTE_EVIDENCE_ROOT.",
                    },
                    "execute": {"type": "boolean", "default": False},
                },
                required=["coordinate", "model", "destination"],
            ),
            handler=md_engine_water_topology,
        ),
        ToolSpec(
            name="md_system_preflight",
            description=(
                "Check whether MD system/topology/force-field/backend references are declared. "
                "Optionally plan packing, check local GRO/TOP or AMBER pairs with OpenMM, or render a GROMACS chain. 旧目录只读检查生产进度、检查点与轨迹扩散 MSD 选区: parameters.gromacs_directory."
            ),
            input_schema=object_schema(
                {
                    "system_asset_ref": {"type": "string"},
                    "topology_ref": {"type": "string"},
                    "coordinate_ref": {"type": "string"},
                    "force_field_ref": {"type": "string"},
                    "box_ref": {"type": "string"},
                    "backend_profile_ref": {"type": "string"},
                    "trajectory_ref": {"type": "string"},
                    "parameters": {"type": "object", "properties": {
                        "gromacs_directory": {
                            "type": "string", "minLength": 1,
                            "description": "Use alone or with extend_production_steps. Inspect staged local pipeline files inside project/evidence root by seed. For completed runs, pass replicas[].interface_inputs to md_analysis_interface with analysis options, or check interface_diagnostic for missing original files. For supported GRO/TOP pairs, merge msd_options.sampling and one groups[].com or groups[].sites[].options into interface_inputs. No scheduler query, launch or inference of never started.",
                        },
                        "extend_production_steps": {
                            "type": "integer", "minimum": 1,
                            "description": "With gromacs_directory only: 只读规划延长生产段. Preview extra steps beyond verified completion and scheduled NEW frames, not resume or execution. No TPR edits or checkpoint decoding.",
                        },
                        "openmm_final_gro": {
                            "type": "object",
                            "description": "Optional OpenMM replica final_gro receipt for local openmm_check + gromacs_pipeline. Compare current GRO/TOP hashes and declared nonbonded settings; no physical continuation.",
                        },
                        "openmm_check":{"type":"boolean","description":"Read local GRO/TOP paths and construct a neutral OpenMM system without running dynamics."},
                        "verify_packmol_positions":{"type":"boolean","description":"Check the initial GRO atom positions against the original recipe and topology order, including each region of a shared salt ion. Screen periodic contacts between distinct molecules involving a mobile component in the orthorhombic box, allowing 5% of the requested tolerance and coordinate rounding."},
                        "packmol":{"type":"object","description":"Neutral mixture. Supply box_nm [x,y,z], seed, tolerance_angstrom and components with name, charge_e and count or target_mol_L (ties up). Optional z_nm slab [lo,hi] sets target volume. fixed=true preserves one electrode PDB. Uses name.pdb in topology order."},
                        "cutoff_nm":{"type":"number","exclusiveMinimum":0,"description":"Check against half the shortest GRO cell height via OpenMM."},
                        "gromacs_pipeline": {"type":"object","description":"Render Bash for local .gro and .top basenames. With openmm_check=true, local paths to a standalone GRO/TOP pair can return pipeline.staging.engine_inputs for preview; no files are staged. Supply mdp texts keyed em/nvt/npt/production and distinct integer seeds. Use resume=nvt/npt/production for interrupted dynamics. For a verified finished stage and unstarted next stage, use after_em, after_nvt or after_npt with the original handoff manifest. confirmed_unstarted_production explicitly confirms the prior job stopped after grompp and production never started; requires the original production input receipt. collect_thermo selects separate production XVGs by observable. collect_current=true also binds a measured velocity TRR and processed TOP for fixed-cell production. require_contiguous_time validates stage init-step and tinit. Optional equilibration maps nvt/npt to Temperature (K), Pressure (bar) or Density (kg/m3) with [min_mean, max_mean, max_abs_half_drift, even_tail_count]. Fixed-box EDRs do not contain Density or Volume."}
                    }},
                    "resources": {"type": "object"},
                    "task_id": {"type": "string"},
                }
            ),
            handler=md_system_preflight,
        ),
        ToolSpec(
            name="md_engine_gromacs_remote_smoke",
            description="Run short remote GROMACS module/executable smoke.",
            input_schema=remote_schema("GROMACS/2022", "gmx"),
            handler=md_engine_gromacs_remote_smoke,
        ),
        ToolSpec(
            name="md_engine_gromacs_run",
            description=(
                "Submit a GROMACS TPR or an EM/NVT/NPT/production pipeline with operation=submit and execute=true. "
                "Use preview only when a plan is requested; no prior md_system_preflight call is required. "
                "Also inspect, collect or analyze a remote run. The local machine never runs GROMACS."
            ),
            input_schema=object_schema(
                {
                    "operation": {
                        "type": "string",
                        "enum": ["preview", "submit", "status", "collect", "analyze", "reconcile"],
                    },
                    "target": {"type": "string"},
                    "remote_workdir": {"type": "string"},
                    "remote_root": {"type": "string"},
                    "tpr_path": {"type": "string"},
                    "pipeline": object_schema(
                        {
                            "coordinate": {"type": "string", "description": "Staged GRO basename"},
                            "topology": {"type": "string", "description": "Staged TOP basename"},
                            "mdp": object_schema(
                                {stage: {"type": "string", "minLength": 1, "maxLength": 32768}
                                 for stage in ("em", "nvt", "npt", "production")},
                                required=["em", "nvt", "npt", "production"],
                            ),
                            "seeds": {"type": "array", "minItems": 1, "maxItems": 64,
                                      "items": {"type": "integer", "minimum": 1, "maximum": 2147483647}},
                            "resume": {
                                "type": ["string", "object"],
                                "description": "Interrupted dynamics stage or per-seed map. production resumes the original TPR target only, never extends it. Use after_em, after_nvt or after_npt for a completed boundary with a handoff manifest and no next-stage outputs. confirmed_unstarted_production explicitly confirms a stopped job with a prepared production TPR and no prior production launch. Check scheduler history and original receipts first; missing CPT alone is not evidence. A completed seed requires its original trajectory checksum manifest including the final production GRO. After a collect_thermo export interruption only, map that seed to thermo with the same selection to verify pending sources and finish missing XVGs without mdrun. Use complete for already finished seeds.",
                            },
                            "fixed_box_omissions": {
                                "type": "array", "minItems": 1, "maxItems": 2, "uniqueItems": True,
                                "items": {"enum": ["Density","Volume"]},
                                "description": "Legacy fixed-box export recovery only. Keep original collect_thermo and set every seed to resume=thermo. Explicitly name exactly its unavailable terms. Requires original pending receipts and at least one retained observable. No dynamics.",
                            },
                            "collect_thermo": {
                                "type": "array", "minItems": 1, "maxItems": 4, "uniqueItems": True,
                                "items": {"enum": ["Temperature","Pressure","Density","Volume"]},
                                "description": "Export one named production XVG per term and seed. For fixed-box production select only Temperature or Pressure; Density and Volume require a dynamic box. After collect, transfer exact files and pass each successful thermo_results entry's thermo_inputs[term] to md_analysis_energy_table with local path. No automatic pooling.",
                            },
                            "collect_charge_profile": {
                                "type": "boolean", "default": False,
                                "description": "Collect each production processed TOP with full XTC/TRR for static charge profiles, including existing runs. No velocities required. Pass one charge_profile_inputs item to md_analysis_interface with project_root and slab settings. Not for charge current or alchemical states.",
                            },
                            "collect_current": {
                                "type": "boolean",
                                "description": "Also collect production TRR, processed TOP and MDP for charge-current analysis. Fixed-cell unbiased production only. Set nstvout explicitly; nstxout and nstfout must be zero or multiples of nstvout. No MDP settings are modified.",
                            },
                            "production_max_hours": {
                                "type": "number", "exclusiveMinimum": 0,
                                "description": "Optional per-seed production mdrun -maxh. A checkpoint stop before the target step is incomplete. Use a new deffnm and resume=production after verifying the job.",
                            },
                            "equilibration": {"type": "object"},
                            "require_contiguous_time": {"type": "boolean", "description": "Check absolute dynamics step and time across NVT, NPT and production."},
                            "plumed": object_schema(
                                {"input_file": {"type": "string"}, "outputs": {"type": "array",
                                 "items": {"enum": ["COLVAR", "HILLS"]}, "minItems": 1, "maxItems": 2}},
                                required=["input_file", "outputs"],
                            ),
                        },
                        required=["coordinate", "topology", "mdp", "seeds"],
                    ),
                    "response_detail": {"enum": ["summary", "full"]},
                    "expected_input_identity": {"type": "object"},
                    "deffnm": {"type": "string"},
                    "job_name": {"type": "string"},
                    "job_id": {"type": "string"},
                    "module": {"type": "string"},
                    "executable": {"type": "string"},
                    "runtime_prefix": {"type": "string", "minLength": 1},
                    "resources": slurm_resources,
                    "artifact_names": {"type": "array", "items": {"type": "string"}},
                    "analysis_kind": {"type": "string", "enum": ["energy", "msd", "rdf"]},
                    **GromacsRdfParameters.model_json_schema()["properties"],
                    **GromacsMsdParameters.model_json_schema()["properties"],
                    "analysis_source_path": {"type": "string"},
                    "analysis_output_name": {"type": "string"},
                    "analysis_dir": {"type": "string"},
                    "analysis_selection": {"type": "string", "minLength": 1, "maxLength": 120},
                    "analysis_index_path": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                    "project_lease_path": {"type": "string"},
                    "project_operation": {"type": "string"},
                    "lease_id": {"type": "string"},
                    "project_root": {"type": "string"},
                    "execute": {"type": "boolean"},
                    "run_id": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 7200},
                },
                required=["operation", "remote_workdir"],
            ),
            handler=md_engine_gromacs_run,
        ),
        ToolSpec(
            name="md_engine_lammps_remote_smoke",
            description="Run short remote LAMMPS module/executable smoke.",
            input_schema=remote_schema("LAMMPS/2Jul2021", "lmp"),
            handler=md_engine_lammps_remote_smoke,
        ),
        ToolSpec(
            name="md_engine_lammps_protocol_preview",
            description="Validate a linear LAMMPS project deck with staged inputs, unit style, trajectory cadence and restart outputs. Returns the contract used by project preparation.",
            input_schema=object_schema(
                {
                    "deck": {"type": "string", "minLength": 1, "maxLength": 262144},
                    "input_names": {"type": "array", "minItems": 1, "items": {"type": "string"}},
                    "first_step": {"type": "integer", "minimum": 0},
                    "data_text": {"type": "string", "maxLength": 2097152, "description": "Optional content of the staged read_data structure for topology inspection."},
                },
                required=["deck", "input_names"],
            ),
            handler=md_engine_lammps_protocol_preview,
        ),
        ToolSpec(
            name="md_engine_lammps_run",
            description="Validate, submit, observe or collect a staged linear LAMMPS job. Submissions use the reviewed deck and staged inputs bound by SHA-256.",
            input_schema=object_schema(
                {
                    "operation": {"enum": ["preview", "submit", "status", "collect", "reconcile"]},
                    "target": {"type": "string"},
                    "remote_workdir": {"type": "string"},
                    "remote_root": {"type": "string"},
                    "input_file": {"type": "string"},
                    "deck": {"type": "string", "minLength": 1, "maxLength": 48_000},
                    "expected_input_identity": {"type": "object"},
                    "first_step": {"type": "integer", "minimum": 0},
                    "resources": slurm_resources,
                    "module": {"type": "string"},
                    "executable": {"type": "string"},
                    "job_name": {"type": "string"},
                    "job_id": {"type": "string"},
                    "deffnm": {"type": "string"},
                    "project_root": {"type": "string"},
                    "project_lease_path": {"type": "string"},
                    "project_operation": {"type": "string"},
                    "lease_id": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                    "run_id": {"type": "string"},
                    "execute": {"type": "boolean"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 120},
                    "response_detail": {"enum": ["summary", "full"]},
                },
                required=["operation", "remote_workdir", "remote_root"],
            ),
            handler=md_engine_lammps_run,
        ),
        ToolSpec(
            name="md_engine_cp2k_remote_smoke",
            description="Run short remote CP2K module/executable smoke.",
            input_schema=remote_schema("CP2K/8.2-toolchain", "cp2k"),
            handler=md_engine_cp2k_remote_smoke,
        ),
    ]


def remote_schema(_module: str, _executable: str) -> JsonDict:
    return object_schema(
        {
            "target": {"type": "string"},
            "module": {"type": "string"},
            "executable": {"type": "string"},
            "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300},
        }
    )


def md_engine_profile(_arguments: JsonDict) -> JsonDict:
    audit_text = read_audit_text("cluster-yzw-audit.txt")
    executable_names = {
        "gromacs": ("gmx", "gmx_mpi"),
        "lammps": ("lmp", "lmp_mpi", "lammps"),
        "cp2k": ("cp2k.psmp", "cp2k.ssmp", "cp2k"),
        "qe": ("pw.x",),
        "plumed": ("plumed",),
    }
    local_executables = {
        engine: next(
            (str(Path(path).resolve()) for name in names if (path := shutil.which(name))),
            None,
        )
        for engine, names in executable_names.items()
    }
    local = {"python": MAIN_PYTHON, "openmm": "unavailable", "openmm_platforms": []}
    try:
        import openmm

        local["openmm"] = getattr(openmm, "__version__", "unknown")
        local["openmm_platforms"] = [
            openmm.Platform.getPlatform(index).getName()
            for index in range(openmm.Platform.getNumPlatforms())
        ]
    except (ImportError, OSError, RuntimeError) as exc:
        local["openmm_error"] = type(exc).__name__
    return md_engine_boundary_payload(
        {
            "status": "ok",
            "local": {**local, "executables": local_executables},
            "remote": {
                "target": "yzw-cluster",
                "module_hints": [
                    item
                    for item in ["GROMACS/2022", "LAMMPS/2Jul2021", "CP2K/8.2-toolchain"]
                    if item in audit_text
                ],
                "executables_seen": [
                    item
                    for item in ["gmx", "gmx_mpi", "lmp", "lmp_mpi", "cp2k", "cp2k.psmp"]
                    if item in audit_text
                ],
            },
        }
    )


def md_engine_openmm_probe(arguments: JsonDict) -> JsonDict:
    code = """
import json
import tempfile
import openmm
print(json.dumps({"openmm": getattr(openmm, "__version__", "unknown")}))
"""
    result = run_process(
        command=[MAIN_PYTHON, "-c", code],
        workdir=tempfile.gettempdir(),
        timeout_seconds=int(arguments.get("timeout_seconds") or 60),
        tool_id="openmm-probe",
        env_id="main-python",
        side_effect_level="P1_local_process",
        qualification_boundary="OpenMM import/version probe only",
    )
    return md_engine_boundary_payload(
        result, evidence_ceiling="developer_tool_md_import_probe_only"
    )


def md_engine_lammps_protocol_preview(arguments: JsonDict) -> JsonDict:
    from chem_compute_md.lammps_project import inspect_deck, inspect_lammps_data

    try:
        observations = inspect_deck(arguments["deck"], arguments["input_names"], arguments.get("first_step", 0))
        if "data_text" in arguments:
            observations["input_data"] = inspect_lammps_data(arguments["data_text"].encode(), observations)
    except (ImportError, ValueError) as exc:
        return md_engine_boundary_payload({"status": "BLOCK", "blockers": ["invalid_lammps_deck"], "diagnostic": str(exc)})
    return md_engine_boundary_payload(
        {"status": "planned", "protocol": observations,
         "qualification_boundary": "Deck and staged file roles, optionally with text topology parsing. Native validation requires the authorized project route."},
        evidence_ceiling="developer_tool_md_lammps_protocol_preview",
    )


def md_engine_plumed_plan(arguments: JsonDict) -> JsonDict:
    from chem_compute_md.plumed_input import (
        PlumedProtocol,
        PlumedSurfaceProtocol,
        render_plumed,
        render_plumed_surface,
    )

    try:
        protocol = arguments["protocol"]
        if "axes" in protocol:
            plan = render_plumed_surface(PlumedSurfaceProtocol.model_validate(protocol))
        else:
            plan = render_plumed(PlumedProtocol.model_validate(protocol))
    except ValueError as exc:
        return md_engine_boundary_payload({"status": "BLOCK", "blockers": ["invalid_plumed_protocol"], "diagnostic": str(exc)})
    return md_engine_boundary_payload(
        {"status": "planned", **plan, "execution_performed": False,
         "qualification_boundary": "PLUMED input rendering and analysis handoff only"},
        evidence_ceiling="developer_tool_md_plumed_plan",
    )


def md_engine_openmm_run(arguments: JsonDict) -> JsonDict:
    from chem_compute_md.openmm_run import reopen_extension, run_openmm

    if (arguments.get("execute") or "reopen" in arguments) and _gromacs_execution_mode(arguments) == ExecutionMode.CONTROLLED:
        return md_engine_boundary_payload({"status": "BLOCK", "blockers": ["openmm_local_controlled_route_unavailable"]})
    try:
        if "reopen" in arguments:
            if len(arguments) != 1:
                raise ValueError("reopen is read-only and cannot be combined with other options")
            try:
                result = reopen_extension(arguments["reopen"])
            except (OSError, TypeError, KeyError, AttributeError, ValueError) as exc:
                raise ValueError(
                    "Cannot verify extension. Check the final directory, original inputs, "
                    "ordered parent_dirs, seed, protocol, record.json and checkpoint files."
                ) from exc
        else:
            result = run_openmm(arguments)
    except (ImportError, OSError, ValueError, KeyError, RuntimeError) as exc:
        result = {"status": "BLOCK", "blockers": ["openmm_local_run_blocked"], "diagnostic": str(exc)}
    return md_engine_boundary_payload(result, evidence_ceiling="developer_tool_md_openmm_local_run")


def md_engine_water_topology(arguments: JsonDict) -> JsonDict:
    from chem_compute_md.water_topology import prepare_water

    try:
        if arguments.get("execute") and _gromacs_execution_mode(arguments) == ExecutionMode.CONTROLLED:
            raise ValueError("controlled local water export unavailable")
        result = prepare_water(arguments)
    except (ImportError, OSError, ValueError, KeyError, IndexError, RuntimeError) as exc:
        result = {"status": "BLOCK", "blockers": ["water_topology_blocked"], "diagnostic": str(exc)}
    return md_engine_boundary_payload(result, evidence_ceiling="developer_tool_md_system_readiness_only")


def md_system_preflight(arguments: JsonDict) -> JsonDict:
    required_refs = [
        "system_asset_ref",
        "topology_ref",
        "coordinate_ref",
        "force_field_ref",
        "box_ref",
        "backend_profile_ref",
    ]
    refs = {field: optional_string(arguments.get(field)) for field in required_refs}
    missing = [field for field, value in refs.items() if not value]
    blockers = ["md_system_readiness_refs_missing"] if missing else []
    details = {}
    parameters = arguments.get("parameters") or {}
    if "gromacs_directory" in parameters or "extend_production_steps" in parameters:
        from .gromacs_directory import inspect_directory

        if (
            "gromacs_directory" not in parameters
            or set(parameters) - {"gromacs_directory", "extend_production_steps"}
            or set(arguments) - {"parameters", "task_id"}
        ):
            raise ValueError("use parameters.gromacs_directory alone or with extend_production_steps")
        return md_engine_boundary_payload(
            inspect_directory(parameters["gromacs_directory"], parameters.get("extend_production_steps")),
            evidence_ceiling="local_gromacs_directory_observation_only",
        )
    verify_positions = parameters.get("verify_packmol_positions", False)
    if not missing and ("packmol" in parameters or parameters.get("openmm_check") or "cutoff_nm" in parameters or verify_positions):
        from chem_compute_md.solution import packing, topology_check

        try:
            if "packmol" in parameters:
                details["packing"] = packing(parameters["packmol"], Path(refs["coordinate_ref"]).name)
            if parameters.get("openmm_check") or "cutoff_nm" in parameters or verify_positions:
                details["openmm"] = topology_check(
                    refs["coordinate_ref"], refs["topology_ref"], parameters.get("packmol"),
                    parameters.get("cutoff_nm"), verify_packmol_positions=verify_positions,
                )
        except (ImportError, OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError) as exc:
            blockers.append("md_solution_check_failed")
            details["solution_diagnostic"] = str(exc)
    if not missing and "gromacs_pipeline" in parameters:
        from chem_compute_md.stage_chain import stage_plan

        try:
            coordinate = str(refs["coordinate_ref"])
            topology = str(refs["topology_ref"])
            spec = parameters["gromacs_pipeline"]
            if details.get("openmm", {}).get("gro_openmm_aliases"):
                raise ValueError(
                    "OpenMM aliases differ from TOP atom names; grompp may reject this GRO. "
                    "Use the TOP names in order, or re-export the completed OpenMM run with "
                    "export_final_gro=true and use final_gro.structure_inputs."
                )
            checked_pair = parameters.get("openmm_check") is True and "openmm" in details
            if checked_pair and (
                Path(coordinate).name != coordinate or Path(topology).name != topology
            ):
                from chem_compute_md.gromacs_request_plan import checked_pipeline_preview

                details["pipeline"] = checked_pipeline_preview(
                    spec, coordinate, topology, details["openmm"]
                )
            else:
                details["pipeline"] = stage_plan(spec, coordinate, topology)
            if checked_pair:
                from chem_compute_md.gromacs_request_plan import openmm_input_review

                details.update(
                    openmm_input_review(details["openmm"], spec, parameters.get("openmm_final_gro"))
                )
        except ValueError as exc:
            blockers.append("invalid_gromacs_pipeline")
            details["diagnostic"] = str(exc)
    trajectory_ref = optional_string(arguments.get("trajectory_ref"))
    trajectory_blockers = [] if trajectory_ref else ["trajectory_not_produced"]
    return md_engine_boundary_payload(
        {
            "status": "PASS" if not blockers else "BLOCK",
            "references_declared": not missing,
            **details,
            "references_validated": False,
            "runnable_system_verified": False,
            **refs,
            "missing_refs": missing,
            "blockers": blockers,
            "trajectory_readiness": {
                "status": "PASS" if trajectory_ref else "BLOCK",
                "trajectory_ref": trajectory_ref,
                "blockers": trajectory_blockers,
                "qualification_boundary": (
                    "Checks trajectory_ref presence only; the referenced trajectory is not read or validated"
                ),
            },
            "qualification_boundary": (
                "Local files are read for openmm_check, cutoff_nm or verify_packmol_positions. Does not verify a runnable system, "
                "run MD, validate force-field science, or release claim evidence"
            ),
        },
        evidence_ceiling="developer_tool_md_system_readiness_only",
    )


def md_engine_gromacs_remote_smoke(arguments: JsonDict) -> JsonDict:
    return remote_engine_probe(
        arguments, default_module="GROMACS/2022", default_executable="gmx_mpi"
    )


GROMACS_ASSIST_MAX_NODES = 1
GROMACS_ASSIST_MAX_CPUS = 16
GROMACS_ASSIST_MAX_WALLTIME_SECONDS = 30 * 60
GROMACS_ASSIST_RESOURCE_KEYS = frozenset(
    {"nodes", "cpus_per_task", "cpus", "ntasks", "mem", "walltime", "time", "partition", "nodelist", "immediate", "exclusive"}
)


def _gromacs_execution_mode(arguments: JsonDict) -> ExecutionMode:
    return active_execution_mode() or normalize_execution_mode(
        arguments.get("execution_mode"), default=configured_execution_mode()
    )


def _gromacs_project_log_arguments(
    arguments: JsonDict, *, plan: JsonDict, run_id: str
) -> JsonDict | None:
    lease_path = optional_string(arguments.get("project_lease_path"))
    operation = optional_string(arguments.get("project_operation"))
    if not lease_path or not operation:
        return None
    remote_paths = [str(plan["remote_workdir"])]
    if plan.get("input_digests"):
        remote_paths.extend(str(PurePosixPath(plan["remote_workdir"]) / name) for name in plan["input_digests"])
    elif plan.get("operation") != "analyze" or plan.get("analysis_kind") in {"msd", "rdf"}:
        remote_paths.append(str(plan["tpr_path"]))
    if plan.get("analysis_source_path"):
        remote_paths.append(str(plan["analysis_source_path"]))
    if plan.get("analysis_index_path"):
        remote_paths.append(str(plan["analysis_index_path"]))
    return {
        "project_lease_path": lease_path,
        "lease_id": arguments.get("lease_id"),
        "project_root": arguments.get("project_root"),
        "run_id": run_id,
        "operation": operation,
        "action": str(plan.get("operation") or "md_engine_gromacs_run"),
        "engine": "md",
        "target": str(plan["target"]),
        "task_path": str(plan["remote_workdir"]),
        "remote_paths": list(dict.fromkeys(remote_paths)),
        "resources": _gromacs_resource_scope(plan),
        "job_id": plan.get("job_id"),
    }


def _record_gromacs_project_event(
    arguments: JsonDict,
    *,
    plan: JsonDict,
    run_id: str,
    event: str,
    status: str,
    result_summary: str | None = None,
) -> JsonDict | None:
    record_arguments = _gromacs_project_log_arguments(arguments, plan=plan, run_id=run_id)
    if record_arguments is None:
        return None
    return record_project_execution(
        {
            **record_arguments,
            "event": event,
            "status": status,
            "result_summary": result_summary or status,
        }
    )


def md_engine_gromacs_run(arguments: JsonDict) -> JsonDict:
    """Run a bounded GROMACS request through the cluster-provided executable.

    This handler owns the engine command shape. It intentionally does not install
    or import a local MD runtime and never accepts caller-supplied shell text.
    """

    run_id = optional_string(arguments.get("run_id")) or f"md-gromacs-{uuid.uuid4().hex[:16]}"
    plan, blockers = _gromacs_run_plan(arguments, run_id=run_id)
    return _response_detail(_md_remote_run(arguments, plan, blockers), arguments)


def md_engine_lammps_run(arguments: JsonDict) -> JsonDict:
    if arguments.get("project_lease_path"):
        arguments = {**arguments, "project_operation": arguments["operation"]}
    run_id = optional_string(arguments.get("run_id")) or f"md-lammps-{uuid.uuid4().hex[:16]}"
    plan, blockers = lammps_run_plan(arguments, run_id=run_id)
    if (
        arguments["operation"] == "submit" and arguments.get("execute") is True
        and not arguments.get("project_lease_path") and not arguments.get("authorization_ticket_path")
    ):
        blockers.append("lammps_project_lease_or_ticket_required")
    return _response_detail(_md_remote_run(arguments, plan, blockers), arguments)


def _response_detail(result, arguments):
    if arguments.get("response_detail") != "summary":
        return result
    compact = {**result}
    plan = compact.get("plan")
    if isinstance(plan, dict) and "pipeline" in plan:
        pipeline = plan["pipeline"]
        compact["plan"] = {
            **plan,
            "pipeline": {
                **pipeline,
                "replicas": [
                    {key: value for key, value in row.items() if key != "bash"}
                    for row in pipeline["replicas"]
                ],
            },
        }
    execution = compact.get("execution")
    if isinstance(execution, dict):
        compact["execution"] = {key: value for key, value in execution.items() if key != "command_preview"}
    compact["response_detail"] = "summary"
    return compact


def _md_remote_run(arguments, plan, blockers):
    run_id = plan["run_id"]
    operation = plan["operation"]
    engine = plan.get("md_engine", "gromacs")
    command_name = f"md_engine_{engine}_run"
    if operation == "submit" and _gromacs_execution_mode(arguments) in {
        ExecutionMode.ASSIST,
        ExecutionMode.REPRODUCIBLE,
    }:
        blockers.extend(_gromacs_assist_submit_blockers(arguments, plan))
    if blockers:
        return md_engine_boundary_payload(
            {
                "status": "BLOCK",
                "operation": operation,
                "run_id": run_id,
                "plan": plan,
                "blockers": sorted(set(blockers)),
                "submission_performed": False,
                "collection_performed": False,
                "scientific_warnings": [],
            },
            evidence_ceiling="developer_tool_md_gromacs_boundary_only",
        )

    if operation == "preview":
        return md_engine_boundary_payload(
            {
                "status": "planned",
                "operation": operation,
                "run_id": run_id,
                "plan": plan,
                "submission_performed": False,
                "collection_performed": False,
                "scientific_warnings": _gromacs_scientific_warnings(),
            },
            evidence_ceiling="developer_tool_md_gromacs_plan_only",
        )

    if operation == "status":
        return _gromacs_status(arguments, plan=plan, run_id=run_id)

    if operation == "reconcile":
        return _md_reconcile(plan)

    if operation == "analyze":
        return _gromacs_analyze(arguments, plan=plan, run_id=run_id)

    if operation == "collect":
        return _gromacs_collect(arguments, plan=plan, run_id=run_id)

    if operation != "submit":
        return md_engine_boundary_payload(
            {
                "status": "BLOCK",
                "operation": operation,
                "run_id": run_id,
                "plan": plan,
                "blockers": ["gromacs_operation_unsupported"],
                "submission_performed": False,
                "collection_performed": False,
            },
            evidence_ceiling="developer_tool_md_gromacs_boundary_only",
        )

    if arguments.get("execute") is not True:
        return md_engine_boundary_payload(
            {
                "status": "planned",
                "operation": operation,
                "run_id": run_id,
                "plan": plan,
                "submission_required": True,
                "submission_performed": False,
                "collection_performed": False,
                "scientific_warnings": _gromacs_scientific_warnings(),
            },
            evidence_ceiling="developer_tool_md_gromacs_plan_only",
        )

    authorization = _gromacs_authorization(arguments, plan=plan, operation="submit")
    if authorization.get("status") not in {"authorized", "not_required"}:
        return md_engine_boundary_payload(
            {
                "status": "BLOCK",
                "operation": operation,
                "run_id": run_id,
                "plan": plan,
                "authorization": authorization,
                "blockers": list(authorization.get("blockers") or ["authorization_required"]),
                "submission_performed": False,
                "collection_performed": False,
            },
            evidence_ceiling="developer_tool_md_gromacs_boundary_only",
        )

    mode = _gromacs_execution_mode(arguments)
    bounded_submit = authorization.get("status") == "not_required"
    project_record = _gromacs_project_log_arguments(arguments, plan=plan, run_id=run_id)
    record_arguments = {
        "ticket_path": optional_string(arguments.get("authorization_ticket_path")),
        "command": command_name,
        "target": plan["target"],
        "run_id": run_id,
    }
    try:
        if project_record is not None:
            started = _record_gromacs_project_event(
                arguments, plan=plan, run_id=run_id, event="started", status="started"
            )
        elif bounded_submit:
            started = record_job_execution(
                arguments,
                run_id=run_id,
                command=command_name,
                target=str(plan["target"]),
                status="started",
                execution_mode=mode.value,
            )
        else:
            started = authorization_record_execution({**record_arguments, "status": "started"})
    except Exception as exc:
        started = {"status": "failed", "error": type(exc).__name__}
    if started is None or started.get("status") != "ok":
        return md_engine_boundary_payload(
            {
                "status": "BLOCK",
                "blockers": ["execution_record_not_saved"],
                "execution_record": started,
                "submission_performed": False,
            }
        )
    command = _gromacs_submit_command(plan)
    execution = run_remote_process(
        target=plan["target"],
        remote_command=command,
        timeout_seconds=plan["timeout_seconds"],
        tool_id=f"md-{engine}-submit",
        side_effect_level="P5_remote_scheduler_write",
    )
    job_id = _parse_job_id(str(execution.get("stdout") or ""))
    status = "submitted" if execution.get("status") == "completed" and job_id else "failed"
    blockers = (
        [] if status == "submitted" else ["gromacs_scheduler_submit_failed_check_lock_before_retry"]
    )
    try:
        if project_record is not None:
            record = _record_gromacs_project_event(
                arguments,
                plan={**plan, "job_id": job_id},
                run_id=run_id,
                event="completed" if status == "submitted" else "failed",
                status=status,
                result_summary=status,
            )
        elif bounded_submit:
            record = record_job_execution(
                arguments,
                run_id=run_id,
                command=command_name,
                target=str(plan["target"]),
                status=status,
                job_id=job_id,
                execution_mode=mode.value,
            )
        else:
            record = authorization_record_execution(
                {**record_arguments, "status": status, "job_id": job_id}
            )
    except Exception as exc:
        record = {"status": "failed", "error": type(exc).__name__}
    return md_engine_boundary_payload(
        {
            "status": status,
            "operation": operation,
            "run_id": run_id,
            "plan": plan,
            "job_id": job_id,
            "execution_record": record,
            "retry_permitted": False,
            "authorization": authorization,
            "execution": execution,
            "submission_performed": status == "submitted",
            "collection_performed": False,
            "blockers": blockers,
            "scientific_warnings": _gromacs_scientific_warnings(),
        },
        evidence_ceiling=f"developer_tool_md_{engine}_scheduler_submit_only",
    )


def _gromacs_assist_submit_blockers(arguments: JsonDict, plan: JsonDict) -> list[str]:
    """Keep ordinary exploratory scheduler submits strictly short and single-input."""

    blockers: list[str] = []
    tpr_path = arguments.get("tpr_path")
    if not plan.get("input_digests") and (
        not isinstance(tpr_path, str)
        or not tpr_path.strip()
        or Path(tpr_path.strip()).suffix.lower() != ".tpr"
    ):
        blockers.append("gromacs_assist_tpr_input_required")
    resources = arguments.get("resources")
    if resources is not None and not isinstance(resources, dict):
        blockers.append("gromacs_assist_resources_invalid")
        resources = {}
    resources = resources or {}
    if set(resources) - GROMACS_ASSIST_RESOURCE_KEYS:
        blockers.append("gromacs_assist_batch_or_array_control_forbidden")
    planned_resources = dict(plan.get("resources") or {})
    if planned_resources.get("nodes") != GROMACS_ASSIST_MAX_NODES:
        blockers.append("gromacs_assist_nodes_exceeded")
    if int(planned_resources.get("cpus_per_task") or 0) > GROMACS_ASSIST_MAX_CPUS:
        blockers.append("gromacs_assist_cpus_exceeded")
    walltime_seconds = int(planned_resources.get("walltime_seconds") or 0)
    if walltime_seconds <= 0 or walltime_seconds > GROMACS_ASSIST_MAX_WALLTIME_SECONDS:
        blockers.append("gromacs_assist_walltime_exceeded")
    return sorted(set(blockers))


def _gromacs_authorization(arguments: JsonDict, *, plan: JsonDict, operation: str) -> JsonDict:
    mode = _gromacs_execution_mode(arguments)
    remote_paths = [str(plan["remote_workdir"])]
    if plan.get("input_digests"):
        remote_paths.extend(str(PurePosixPath(plan["remote_workdir"]) / name) for name in plan["input_digests"])
    elif operation != "analyze" or plan.get("analysis_kind") in {"msd", "rdf"}:
        remote_paths.append(str(plan["tpr_path"]))
    if plan.get("analysis_source_path"):
        remote_paths.append(str(plan["analysis_source_path"]))
    if plan.get("analysis_index_path"):
        remote_paths.append(str(plan["analysis_index_path"]))
    if plan.get("analysis_dir"):
        remote_paths.append(str(plan["analysis_dir"]))
    if arguments.get("project_lease_path") and (
        arguments.get("project_operation") or plan.get("md_engine") == "lammps"
    ):
        requested_operation = operation if plan.get("md_engine") == "lammps" else arguments["project_operation"]
        return validate_project_lease_scope(
            arguments,
            target=str(plan["target"]),
            engine="md",
            operation=str(requested_operation),
            remote_paths=remote_paths,
            resources=_gromacs_resource_scope(plan),
        )
    if mode in {ExecutionMode.ASSIST, ExecutionMode.REPRODUCIBLE} and operation == "submit" and plan.get("md_engine") != "lammps":
        return {
            "status": "not_required",
            "mode": mode.value,
            "reason": "bounded_single_input_exploration",
        }
    if mode in {ExecutionMode.ASSIST, ExecutionMode.REPRODUCIBLE} and operation in {
        "collect",
        "analyze",
    }:
        return {
            "status": "not_required",
            "mode": mode.value,
            "reason": "bounded_read_only_exploration",
        }
    ticket_path = optional_string(arguments.get("authorization_ticket_path"))
    if not ticket_path:
        return {"status": "missing", "blockers": ["authorization_ticket_path_required"]}
    return validate_authorization_ticket_scope(
        ticket_path=ticket_path,
        command_candidates=[
            f"md_engine_{plan.get('md_engine', 'gromacs')}_run",
            operation,
            "gmx" if operation == "analyze" else "",
            str(plan.get("analysis_kind") or "") if operation == "analyze" else "",
            "sbatch" if operation == "submit" else "",
        ],
        target=str(plan["target"]),
        remote_paths=remote_paths,
        resources=_gromacs_resource_scope(plan),
        expected_artifacts=list(plan["artifact_names"]),
        require_exact_command=False,
        require_remote_namespace=operation in {"submit", "rerun", "cancel", "stage"},
    )


def _gromacs_status(arguments: JsonDict, *, plan: JsonDict, run_id: str) -> JsonDict:
    job_id = str(plan["job_id"])
    execution = run_remote_process(
        target=plan["target"],
        remote_command=quote_linux_args(
            ["sacct", "-j", job_id, "--format=JobID,State,ExitCode,Elapsed,NodeList", "-P", "-n"]
        ),
        timeout_seconds=plan["timeout_seconds"],
        tool_id="md-gromacs-status",
        side_effect_level="P3_remote_probe",
    )
    # A completed SSH query does not establish that the job has finished.
    jobs = parse_sacct_jobs(
        "JobID|State|ExitCode|Elapsed|NodeList\n" + str(execution.get("stdout") or "")
    )
    matching = [job for job in jobs if job.get("JobId") == job_id]
    state = str(matching[0].get("JobState") or "").split() if len(matching) == 1 else []
    raw_state = state[0].upper().rstrip("+") if state else ""
    lifecycle = {
        "PENDING": "pending",
        "CONFIGURING": "pending",
        "REQUEUED": "pending",
        "REQUEUE_HOLD": "pending",
        "RUNNING": "running",
        "COMPLETING": "running",
        "SUSPENDED": "running",
        "RESIZING": "running",
        "STAGE_OUT": "running",
        "COMPLETED": "completed",
        "CANCELLED": "cancelled",
        "PREEMPTED": "cancelled",
        "FAILED": "failed",
        "TIMEOUT": "failed",
        "NODE_FAIL": "failed",
        "OUT_OF_MEMORY": "failed",
        "BOOT_FAIL": "failed",
        "DEADLINE": "failed",
        "REVOKED": "failed",
    }.get(raw_state)
    if lifecycle == "completed" and matching[0].get("ExitCode") != "0:0":
        lifecycle = "failed" if matching[0].get("ExitCode") else None
    transport_ok = execution.get("status") == "completed"
    accounting_pending = transport_ok and not jobs
    if accounting_pending:
        # sacct may lag immediately after sbatch. Keep observing; never collect
        # on the strength of an empty, otherwise successful query.
        lifecycle = "waiting"
    status = "ok" if transport_ok and lifecycle else "BLOCK"
    failure_diagnosis = (
        _gromacs_failure_diagnosis(plan=plan, raw_state=raw_state, job_id=job_id)
        if transport_ok and lifecycle in {"failed", "cancelled"}
        else None
    )
    return md_engine_boundary_payload(
        {
            "status": status,
            "operation": "status",
            "run_id": run_id,
            "plan": plan,
            "job_id": job_id,
            "blockers": [] if status == "ok" else ["gromacs_scheduler_observation_incomplete"],
            "status_evidence_complete": transport_ok and bool(matching) and not accounting_pending,
            "scheduler_terminal_confirmed": transport_ok
            and lifecycle in {"completed", "failed", "cancelled"},
            "scheduler": {
                "status": lifecycle if transport_ok and lifecycle else "unknown",
                "job_id": job_id,
                "raw_state": raw_state,
                "observation_pending": accounting_pending,
                "job_exit_code": matching[0].get("ExitCode") if len(matching) == 1 else None,
                "stdout": execution.get("stdout", ""),
                "stderr": execution.get("stderr", ""),
                "exit_code": execution.get("exit_code"),
            },
            "execution": execution,
            **({"failure_diagnosis": failure_diagnosis} if failure_diagnosis else {}),
            "submission_performed": False,
            "collection_performed": False,
            "scientific_warnings": _gromacs_scientific_warnings(),
        },
        evidence_ceiling="developer_tool_md_gromacs_scheduler_observation_only",
    )


def _md_reconcile(plan):
    engine = plan.get("md_engine", "gromacs")
    prefix = plan["deffnm"]
    names = [f".chem-compute-{engine}-{prefix}.submit"]
    if engine == "gromacs" and not plan.get("pipeline"):
        names.append(".chem-compute-gromacs-submit.lock")
    root = quote_linux(plan["remote_root"])
    workdir = quote_linux(plan["remote_workdir"])
    lines = [
        "set -eu",
        f"resolved_root=$(readlink -f -- {root})",
        'test -d "$resolved_root"',
        'printf "ROOT_OWNER=%s\\n" "$(stat -c %U -- "$resolved_root")"',
        'printf "REMOTE_USER=%s\\n" "$(id -un)"',
        f"if [ ! -e {workdir} ] && [ ! -L {workdir} ]; then printf 'WORKSPACE_ABSENT\\n'; exit 0; fi",
        f"resolved_workdir=$(readlink -f -- {workdir})",
        'case "$resolved_workdir" in "$resolved_root"/*) ;; *) exit 64 ;; esac',
        f"cd -- {workdir}",
    ]
    for name in names:
        lock = quote_linux(name)
        receipt = quote_linux(name + "/job-id")
        bind_prefix = ""
        if name == ".chem-compute-gromacs-submit.lock":
            # Older standalone TPR submissions only saved job-id. New receipts
            # bind the prefix because this lock is shared across the workspace.
            marker = quote_linux(name + "/deffnm")
            bind_prefix = (
                f"elif [ -L {marker} ]; then exit 64; "
                f"elif [ -e {marker} ] && {{ [ ! -f {marker} ] || "
                f"! printf '%s\\n' {quote_linux(prefix)} | cmp -s - {marker}; }}; "
                "then printf 'ATTEMPT_PREFIX_MISMATCH\\n'; "
            )
        lines.append(
            f"if [ -L {lock} ] || [ -L {receipt} ]; then exit 64; "
            f"{bind_prefix}"
            f"elif [ -f {receipt} ]; then "
            f"if IFS= read -r -n 129 receipt < {receipt} && "
            f'test "${{#receipt}}" -lt 129 && test "$(wc -c < {receipt})" -eq "$((${{#receipt}} + 1))"; '
            "then printf 'JOB_ID=%s\\n' \"$receipt\"; "
            "else printf 'ATTEMPT_INVALID_RECEIPT\\n'; fi; "
            f"elif [ -e {lock} ]; then printf 'ATTEMPT_WITHOUT_RECEIPT\\n'; fi"
        )
    execution = run_remote_process(
        target=plan["target"], remote_command="bash -lc " + quote_linux("\n".join(lines)),
        timeout_seconds=min(plan["timeout_seconds"], 30), tool_id=f"md-{engine}-reconcile",
        side_effect_level="P3_remote_probe",
    )
    stdout = str(execution.get("stdout") or "")
    observations = {
        key: match.group(1)
        for key in ("ROOT_OWNER", "REMOTE_USER")
        if (match := re.search(rf"^{key}=([A-Za-z0-9_.-]+)$", stdout, re.M))
    }
    outcomes = [
        line for line in stdout.splitlines()
        if line and not line.startswith(("ROOT_OWNER=", "REMOTE_USER=")) and line != "WORKSPACE_ABSENT"
    ]
    job_id = _parse_job_id(stdout) if len(outcomes) == 1 and execution.get("status") == "completed" else None
    if job_id:
        state = "receipt_found"
    elif execution.get("status") != "completed":
        state = "observation_failed"
    elif outcomes:
        state = "attempt_uncertain"
    else:
        state = "receipt_absent"
    return md_engine_boundary_payload(
        {"status": "ok" if job_id else "BLOCK", "operation": "reconcile", "job_id": job_id,
         "receipt_status": state, "execution": execution, "retry_permitted": False,
         "remote_user": observations.get("REMOTE_USER"), "root_owner": observations.get("ROOT_OWNER"),
         "workspace_present": "WORKSPACE_ABSENT" not in stdout if execution.get("status") == "completed" else None,
         "submission_performed": False, "blockers": [] if job_id else [f"md_{state}"]},
        evidence_ceiling=f"developer_tool_md_{engine}_submission_receipt_only",
    )


def _gromacs_failure_diagnosis(*, plan: JsonDict, raw_state: str, job_id: str) -> JsonDict:
    from chem_compute_md.failure_diagnosis import diagnose_gromacs_failure

    names = [f"{plan['deffnm']}{suffix}" for suffix in (".slurm.err", ".slurm.out", ".log")]
    rows = [{"name": name, "status": "unavailable"} for name in names]
    try:
        execution = run_remote_process(
            target=plan["target"],
            remote_command=build_remote_log_tail_command(
                workdir=plan["remote_workdir"],
                names=names,
                remote_root=plan.get("remote_root") or REMOTE_PROJECT_ROOT,
            ),
            timeout_seconds=min(plan["timeout_seconds"], 30),
            tool_id="md-gromacs-failure-logs",
            side_effect_level="P3_remote_probe",
        )
        if execution.get("status") == "completed" and execution.get("exit_code") == 0:
            rows = decode_remote_log_tails(str(execution.get("stdout") or ""), names=names)
    except (OSError, ValueError, RuntimeError):
        # Diagnosis is supplemental; never erase confirmed accounting evidence.
        pass
    observations = diagnose_gromacs_failure(
        raw_state=raw_state,
        logs={row["name"]: row["text"] for row in rows if row["status"] == "observed"},
    )
    return {
        "schema_version": "chem.compute.md.failure-diagnosis.v1",
        "job_id": job_id,
        "raw_state": raw_state,
        "log_binding": "task_directory_only",
        "logs": [{key: value for key, value in row.items() if key != "text"} for row in rows],
        "observations": observations,
        "retry_performed": False,
        "root_cause_confirmed": False,
    }


def _gromacs_collect(arguments: JsonDict, *, plan: JsonDict, run_id: str) -> JsonDict:
    authorization = _gromacs_authorization(arguments, plan=plan, operation="collect")
    if arguments.get("execute") is True and authorization.get("status") not in {
        "authorized",
        "not_required",
    }:
        return md_engine_boundary_payload(
            {
                "status": "BLOCK",
                "operation": "collect",
                "run_id": run_id,
                "plan": plan,
                "authorization": authorization,
                "blockers": list(authorization.get("blockers") or ["authorization_required"]),
                "submission_performed": False,
                "collection_performed": False,
            },
            evidence_ceiling="developer_tool_md_gromacs_boundary_only",
        )
    if arguments.get("execute") is not True:
        return md_engine_boundary_payload(
            {
                "status": "planned",
                "operation": "collect",
                "run_id": run_id,
                "plan": plan,
                "collection_required": True,
                "submission_performed": False,
                "collection_performed": False,
                "scientific_warnings": _gromacs_scientific_warnings(),
            },
            evidence_ceiling="developer_tool_md_gromacs_collection_plan_only",
        )
    names = list(dict.fromkeys(plan["artifact_names"]))
    lines = [
        "set -euo pipefail",
        f"resolved_root=$(readlink -f -- {quote_linux(plan.get('remote_root') or REMOTE_PROJECT_ROOT)})",
        f"resolved_workdir=$(readlink -f -- {quote_linux(str(plan['remote_workdir']))})",
        'case "$resolved_workdir" in "$resolved_root"|"$resolved_root"/*) ;; *) exit 64 ;; esac',
        'cd -P -- "$resolved_workdir"',
        'test "$PWD" = "$resolved_workdir" || exit 64',
        "artifacts=()",
        "for name in " + " ".join(map(quote_linux, names)) + "; do",
        '  if [[ -f "$name" && ! -L "$name" ]]; then artifacts+=("$name")',
        """  else printf 'MISSING %s\\n' "$name"; fi""",
        "done",
        'if (( ${#artifacts[@]} )); then sha256sum -- "${artifacts[@]}"; fi',
    ]
    if plan.get("pipeline"):
        manifest = quote_linux(f"{plan['deffnm']}.replicas.tsv")
        lines.append(
            f"if [ -f {manifest} ] && [ ! -L {manifest} ]; then "
            f"awk -F '\\t' 'NR>1 && NF==2 {{print \"REPLICA\",$1,$2}}' {manifest}; fi"
        )
        # Read only the small saved manifests. The collection above already
        # hashes each requested trajectory, which may be many GB.
        for replica in plan["pipeline"]["replicas"]:
            if replica.get("dhdl_path"):
                from .gromacs_dhdl_handoff import input_observation

                lines.append(input_observation(replica))
            from .gromacs_interface import inspect_inputs

            lines.append(inspect_inputs(replica["seed"], plan["pipeline"]["interface_inputs"]["topology"]))
            receipt = quote_linux(replica["production_prefix"] + ".trajectory.sha256")
            lines.append(
                f"if [ -f {receipt} ] && [ ! -L {receipt} ]; then "
                f"awk -v seed={replica['seed']} 'NF==2 && length($1)==64 && $1~/^[a-f0-9]+$/ "
                f"&& $2~/^[A-Za-z0-9_.-]+$/ {{print \"BOUND\",seed,$2,$1}}' {receipt}; fi"
            )
    project_record = _gromacs_project_log_arguments(arguments, plan=plan, run_id=run_id)
    if project_record is not None:
        started = _record_gromacs_project_event(
            arguments, plan=plan, run_id=run_id, event="started", status="started"
        )
        if started and started.get("status") != "ok":
            return md_engine_boundary_payload(
                {
                    "status": "BLOCK",
                    "operation": "collect",
                    "run_id": run_id,
                    "authorization": started,
                    "blockers": started.get("blockers") or ["execution_record_not_saved"],
                    "collection_performed": False,
                },
                evidence_ceiling="developer_tool_md_gromacs_boundary_only",
            )
    execution = run_remote_process(
        target=plan["target"],
        remote_command="bash -lc " + quote_linux("\n".join(lines)),
        timeout_seconds=plan["timeout_seconds"],
        tool_id="md-gromacs-collect",
        side_effect_level="P3_remote_read",
    )
    missing = [
        line.split(" ", 1)[1]
        for line in str(execution.get("stdout") or "").splitlines()
        if line.startswith("MISSING ")
    ]
    present = _parse_gromacs_artifact_manifest(
        str(execution.get("stdout") or ""),
        remote_workdir=str(plan.get("analysis_dir") or plan["remote_workdir"]),
    )
    status = "BLOCK" if missing else ("ok" if execution.get("status") == "completed" else "failed")
    blockers = ["gromacs_expected_artifact_missing"] if missing else []
    observed = [row["name"] for row in present] + missing
    if len(observed) != len(names) or set(observed) != set(names):
        blockers.append("gromacs_artifact_manifest_incomplete")
        if status == "ok":
            status = "BLOCK"
    replica_results = []
    thermo_results: list[JsonDict] = []
    interface: JsonDict = {}
    dhdl: JsonDict = {}
    if plan.get("pipeline"):
        outputs = {}
        bound: dict[tuple[int, str], list[str]] = {}
        for line in str(execution.get("stdout") or "").splitlines():
            match = re.fullmatch(r"REPLICA ([0-9]+) ([0-9]+)", line)
            if match:
                seed, code = map(int, match.groups())
                outputs[seed] = code if seed not in outputs else None
            digest = re.fullmatch(r"BOUND ([0-9]+) (\S+) ([0-9a-f]{64})", line)
            if digest:
                key = (int(digest[1]), digest[2])
                bound.setdefault(key, []).append(digest[3])
        replica_results = [
            {"seed": replica["seed"], "exit_code": outputs.get(replica["seed"])}
            for replica in plan["pipeline"]["replicas"]
        ]
        if set(outputs) != {row["seed"] for row in replica_results} or any(
            row["exit_code"] != 0 for row in replica_results
        ):
            blockers.append("gromacs_pipeline_not_complete")
            status = "BLOCK"
        collected = {item["name"]: item["remote_sha256"] for item in present}
        if any(
            bound.get((replica["seed"], name)) != [collected[name]]
            for replica in plan["pipeline"]["replicas"]
            for name in replica["production_artifacts"]
            if name in collected and outputs.get(replica["seed"]) == 0
        ):
            blockers.append("gromacs_production_artifact_mismatch")
            status = "BLOCK"
        if execution.get("status") == "completed" and "gromacs_artifact_manifest_incomplete" not in blockers:
            from .gromacs_interface import handoff as interface_handoff
            from .gromacs_interface import input_stamps

            template = plan["pipeline"]["interface_inputs"]
            observed_stamps = input_stamps(str(execution.get("stdout") or ""))
            interface = interface_handoff(
                template, arguments["pipeline"], observed_stamps,
                collected, outputs, bound, plan["input_digests"][template["topology"]],
            )
            if plan["pipeline"].get("alchemical_output"):
                from .gromacs_dhdl_handoff import handoff

                dhdl = handoff(
                    plan["pipeline"],
                    collected,
                    str(execution.get("stdout") or ""),
                    bound,
                    interface["interface_exclusions"],
                )
        if any("thermo_plan" in replica for replica in plan["pipeline"]["replicas"]):
            from .gromacs_thermo import collected_inputs

            thermo_results, changed = collected_inputs(
                plan["pipeline"]["replicas"], collected, outputs, bound,
                exclusions=interface.get("interface_exclusions", []),
                verified=execution.get("status") == "completed" and "gromacs_artifact_manifest_incomplete" not in blockers,
            )
            if changed:
                blockers.append("gromacs_thermo_production_mdp_mismatch")
                status = "BLOCK"
        if status == "ok":
            for replica in plan["pipeline"]["replicas"]:
                current = replica.get("current_plan")
                if current and collected.get(current["source_mdp"]) != current["source_mdp_sha256"]:
                    blockers.append("gromacs_current_production_mdp_mismatch")
                    status = "BLOCK"
                    break
        if status == "ok" and arguments["pipeline"].get("collect_current"):
            from .gromacs_interface import charge_profile_handoff, current_handoff

            rows, skipped = current_handoff(
                plan["pipeline"],
                observed_stamps,
                collected,
                bound,
                interface["interface_exclusions"],
            )
            interface["current_exclusions"] = skipped
            charge_profile_handoff(interface, rows, collected)
            by_seed = {item["seed"]: item for item in rows}
            for row in replica_results:
                row.update(by_seed.get(row["seed"], {}))
    if project_record is not None:
        _record_gromacs_project_event(
            arguments,
            plan=plan,
            run_id=run_id,
            event="completed" if status == "ok" else "failed",
            status=status,
            result_summary=status,
        )
    return md_engine_boundary_payload(
        {
            "status": status,
            "operation": "collect",
            "run_id": run_id,
            "plan": plan,
            "authorization": authorization,
            "artifact_manifest": {
                "stdout": execution.get("stdout", ""),
                "missing": missing,
                "expected": list(plan["artifact_names"]),
                "present": present,
            },
            "execution": execution,
            "submission_performed": False,
            "collection_performed": status == "ok",
            "blockers": blockers,
            **({"replica_results": replica_results} if plan.get("pipeline") else {}),
            **dhdl,
            **interface,
            **({"thermo_results": thermo_results} if thermo_results else {}),
            "scientific_warnings": _gromacs_scientific_warnings(),
        },
        evidence_ceiling="developer_tool_md_gromacs_artifact_manifest_only",
    )


def _gromacs_analyze(arguments: JsonDict, *, plan: JsonDict, run_id: str) -> JsonDict:
    """Run one bounded, engine-owned GROMACS analysis on the remote cluster."""

    authorization = _gromacs_authorization(arguments, plan=plan, operation="analyze")
    if arguments.get("execute") is not True:
        return md_engine_boundary_payload(
            {
                "status": "planned",
                "operation": "analyze",
                "run_id": run_id,
                "plan": plan,
                "authorization": authorization,
                "analysis_required": True,
                "analysis_performed": False,
                "collection_performed": False,
                "scientific_warnings": _gromacs_scientific_warnings(),
            },
            evidence_ceiling="developer_tool_md_gromacs_analysis_plan_only",
        )
    if authorization.get("status") not in {"authorized", "not_required"}:
        return md_engine_boundary_payload(
            {
                "status": "BLOCK",
                "operation": "analyze",
                "run_id": run_id,
                "plan": plan,
                "authorization": authorization,
                "blockers": list(authorization.get("blockers") or ["authorization_required"]),
                "analysis_performed": False,
                "collection_performed": False,
                "scientific_warnings": _gromacs_scientific_warnings(),
            },
            evidence_ceiling="developer_tool_md_gromacs_analysis_boundary_only",
        )

    command = _gromacs_analysis_command(plan)
    project_record = _gromacs_project_log_arguments(arguments, plan=plan, run_id=run_id)
    if project_record is not None:
        started = _record_gromacs_project_event(
            arguments, plan=plan, run_id=run_id, event="started", status="started"
        )
        if started and started.get("status") != "ok":
            return md_engine_boundary_payload(
                {
                    "status": "BLOCK",
                    "operation": "analyze",
                    "run_id": run_id,
                    "authorization": started,
                    "blockers": started.get("blockers") or ["execution_record_not_saved"],
                    "analysis_performed": False,
                },
                evidence_ceiling="developer_tool_md_gromacs_boundary_only",
            )
    execution = run_remote_process(
        target=plan["target"],
        remote_command=command,
        timeout_seconds=plan["timeout_seconds"],
        tool_id="md-gromacs-analyze",
        side_effect_level="P4_remote_file_write",
    )
    output_name = str(plan["analysis_output_name"])
    versions = re.findall(
        r"^CHEM_MD_MSD_VERSION (.*)$", str(execution.get("stdout") or ""), re.MULTILINE
    )
    msd_version = versions[0].strip() if len(versions) == 1 else ""
    msd_version_ok = plan["analysis_kind"] != "msd" or supported_gromacs_msd_version(msd_version)
    present = _parse_gromacs_artifact_manifest(
        str(execution.get("stdout") or ""),
        remote_workdir=str(plan.get("analysis_dir") or plan["remote_workdir"]),
    )
    missing = [
        line.split(" ", 1)[1]
        for line in str(execution.get("stdout") or "").splitlines()
        if line.startswith("MISSING ")
    ]
    completed = (
        execution.get("status") == "completed"
        and msd_version_ok
        and not missing
        and len(present) == 1
        and present[0]["name"] == output_name
        and present[0]["remote_sha256"] != hashlib.sha256(b"").hexdigest()
    )
    input_identity = _gromacs_analysis_input_identity(str(execution.get("stdout") or ""), plan=plan)
    blockers = [] if completed else ["gromacs_analysis_output_missing"]
    if not input_identity:
        completed = False
        blockers.append("gromacs_analysis_input_identity_unverified")
    if not msd_version_ok:
        blockers = ["gromacs_msd_requires_stable_2025_or_newer"]
    status = "ok" if completed else "failed"
    if project_record is not None:
        _record_gromacs_project_event(
            arguments,
            plan=plan,
            run_id=run_id,
            event="completed" if status == "ok" else "failed",
            status=status,
            result_summary=status,
        )
    analysis_kind = str(plan.get("analysis_kind") or "")
    energy_window = (
        {field: plan[field] for field in ("analysis_start_ps", "analysis_end_ps") if field in plan}
        if analysis_kind == "energy"
        else {}
    )
    observations = {
        "analysis_kind": analysis_kind,
        **energy_window,
        **({"gromacs_version": msd_version} if analysis_kind == "msd" else {}),
        "source_path": plan.get("analysis_source_path"),
        "output_path": posixpath.join(
            str(plan.get("analysis_dir") or plan["remote_workdir"]), output_name
        ),
        "selection": plan.get("analysis_selection"),
        "analysis_input_identity": input_identity if completed else {},
        "parser_parameters": {
            "analysis_kind": analysis_kind,
            "selection": plan.get("analysis_selection"),
            **energy_window,
            **(
                {"runtime_prefix": plan["runtime_prefix"], "executable": plan["executable"]}
                if plan.get("runtime_prefix")
                else {}
            ),
            "input_files": {
                role: posixpath.relpath(str(path), str(plan["remote_workdir"]))
                for role, path in {
                    "source": plan.get("analysis_source_path"),
                    "tpr": plan.get("tpr_path") if analysis_kind in {"msd", "rdf"} else None,
                    "index": plan.get("analysis_index_path"),
                }.items()
                if path
            },
            **({"rdf_parameters": plan["rdf_parameters"]} if analysis_kind == "rdf" else {}),
            **(
                {"msd_parameters": plan["msd_parameters"], "gromacs_version": msd_version}
                if analysis_kind == "msd"
                else {}
            ),
        },
        **({"rdf_parameters": plan["rdf_parameters"]} if analysis_kind == "rdf" else {}),
        **({"msd_parameters": plan["msd_parameters"]} if analysis_kind == "msd" else {}),
        "observations": ([f"{analysis_kind}_xvg_generated"]) if completed else [],
        "scientific_interpretation": (
            "GROMACS 已生成三维周期原子对 RDF, 使用球壳体积和所选粒子密度归一化; 需核对原子组、分析窗口、盒长与均匀体系假设, 尚未评估统计收敛。"
            if completed and analysis_kind == "rdf"
            else "GROMACS 已生成三维原子均方位移; 拟合使用相对参考起点的滞后时间, 不代表线性扩散区间已验证。软件两半拟合差不是置信区间, 短轨迹不授予扩散或采样资格。"
            if completed and analysis_kind == "msd"
            else "GROMACS 已生成分析表; 该文件还不代表统计收敛、单位/PBC 校验或可发布扩散结论。"
            if completed
            else "未生成可用的分析文件。"
        ),
    }
    if completed and analysis_kind == "msd":
        from .msd_profile import GromacsMsdSource

        source = GromacsMsdSource.model_validate(
            {
                **{k: plan["msd_parameters"][k] for k in GromacsMsdParameters.model_fields},
                "trajectory_sha256": input_identity["source"]["sha256"],
                "tpr_sha256": input_identity["tpr"]["sha256"],
                "index_sha256": input_identity.get("index", {}).get("sha256"),
                "gromacs_version": msd_version,
            }
        )
        observations["msd_inputs"] = source.fit_inputs(output_name, present[0]["remote_sha256"])
    if completed and analysis_kind == "energy":
        from .gromacs_thermo import energy_inputs

        inputs = energy_inputs(
            output_name,
            present[0]["remote_sha256"],
            input_identity["source"]["sha256"],
            str(plan.get("analysis_selection") or ""),
        )
        if "shear_xvg" in inputs:
            observations["transport_inputs"] = inputs
            observations["transport_handoff_note"] = (
                "Transfer the exact XVG before using md_analysis_transport_properties. "
                "Supply project_root, method, temperature_k and fixed volume_nm3. "
                "Check the measured tensor components, sampling and ensemble separately."
            )
        else:
            observations["thermo_inputs"] = inputs
            observations["thermo_handoff_note"] = (
                "After transferring the exact XVG, pass thermo_inputs to md_analysis_energy_table "
                "with local project path and one supported legend as column. No local download "
                "or validation of the measured column or units has been performed."
            )
    return md_engine_boundary_payload(
        {
            "status": status,
            "operation": "analyze",
            "run_id": run_id,
            "plan": plan,
            "authorization": authorization,
            "artifact_manifest": {
                "stdout": execution.get("stdout", ""),
                "missing": missing,
                "expected": [output_name],
                "present": present,
            },
            "analysis_result": observations,
            "execution": execution,
            "analysis_performed": completed,
            "retry_permitted": completed,
            "collection_performed": False,
            "blockers": blockers,
            "scientific_warnings": _gromacs_scientific_warnings(),
        },
        evidence_ceiling="developer_tool_md_gromacs_analysis_artifact_only",
    )


def md_engine_lammps_remote_smoke(arguments: JsonDict) -> JsonDict:
    return remote_engine_probe(
        arguments, default_module="LAMMPS/2Jul2021", default_executable="lmp"
    )


def md_engine_cp2k_remote_smoke(arguments: JsonDict) -> JsonDict:
    return remote_engine_probe(
        arguments, default_module="CP2K/8.2-toolchain", default_executable="cp2k.psmp"
    )


def remote_engine_probe(
    arguments: JsonDict, *, default_module: str, default_executable: str
) -> JsonDict:
    target = normalize_remote_target(optional_string(arguments.get("target")))
    module = optional_string(arguments.get("module")) or default_module
    executable = optional_string(arguments.get("executable")) or default_executable
    command = "\n".join(
        [
            "set -e",
            f"module load {quote_linux(module)} >/dev/null 2>&1 || true",
            f"command -v {quote_linux(executable)}",
        ]
    )
    result = run_remote_process(
        target=target,
        remote_command="bash -lc " + quote_linux(command),
        timeout_seconds=int(arguments.get("timeout_seconds") or 60),
        tool_id=executable,
        side_effect_level="P3_remote_probe",
    )
    return md_engine_boundary_payload(
        result, evidence_ceiling="developer_tool_md_remote_probe_only"
    )


def md_engine_boundary_payload(
    payload: JsonDict, *, evidence_ceiling: str = "developer_tool_md_engine_probe_only"
) -> JsonDict:
    result = dict(payload)
    result.setdefault("evidence_ceiling", evidence_ceiling)
    result.setdefault("qualification_boundary", "MD engine availability probe only")
    result["can_promote_to_success"] = False
    result["can_promote_to_claim_evidence"] = False
    result["publication_ready"] = False
    result.setdefault("blockers", [])
    return result
