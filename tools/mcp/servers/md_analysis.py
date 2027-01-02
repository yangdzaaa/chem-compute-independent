from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import tempfile
from collections.abc import Iterable
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from chem_compute_core.execution_mode import (
    ExecutionMode,
    active_execution_mode,
    configured_execution_mode,
)
from chem_mcp_shared import (
    B_DRIVE_MAIN_PYTHON,
    JsonDict,
    ToolSpec,
    object_schema,
    optional_string,
    run_process,
)

if TYPE_CHECKING:
    from chem_compute_md.aimd_mcp import ProjectPaths
    from chem_compute_md.msd_fit import MsdFitParameters

MAIN_PYTHON = str(B_DRIVE_MAIN_PYTHON)


def tools() -> list[ToolSpec]:
    from chem_compute_md.msd_profile import GromacsMsdSource

    digest = {"type": "string", "pattern": "^[0-9a-f]{64}$"}
    lambda_grid = {
        "type": "array", "minItems": 2, "maxItems": 128,
        "items": {
            "type": "array", "minItems": 1, "maxItems": 8,
            "items": {"type": "number", "minimum": 0, "maximum": 1},
        },
        "description": "Native state-index order, vectors in XVG subtitle component order. TI and BAR report last minus first state, even for decreasing lambda. For vector TI omit dudlambda_column; same-window time blocks stay paired.",
    }
    production_receipt = object_schema({
        "seed":{"type":"integer"},"tpr_sha256":digest,"mdp_sha256":digest,
    },required=["seed","tpr_sha256","mdp_sha256"])
    energy_terms = ["Temperature", "Pressure", "Density", "Volume"]
    seed_energy = object_schema({
        term:object_schema({
            "column":{"enum":[term]},
            "gromacs_energy":{"type":"array","minItems":1,"maxItems":1,"items":object_schema({
                "path":{"type":"string","minLength":1},"expected_sha256":digest,"source_edr_sha256":digest,
            },required=["path","expected_sha256","source_edr_sha256"])},
        },required=["column","gromacs_energy"]) for term in energy_terms
    })
    openmm_binding = {
        **object_schema(
            {
                "ensemble_sha256": digest, "trajectory_sha256": digest, "atomic_numbers_sha256": digest,
                "last_step": {"type": "integer", "minimum": 1},
                "segments_sha256": {"type": "array", "minItems": 1, "maxItems": 256, "items": digest},
            },
            required=["ensemble_sha256", "trajectory_sha256", "last_step", "segments_sha256"],
        ),
        "description": "Copy from this seed's OpenMM interface_inputs. Verify seed, topology bytes, clock and ordered TRR files. Only growing density without expected_last_step accepts a committed prefix. Keep the ensemble binding on resume and update each seed from its own manifest.",
    }
    gromacs_binding = object_schema({
        "processed_top_sha256": {**digest, "description":"Keep the production TOP digest when using a single seed's collected charge_profile_inputs."},
        "ensemble_sha256": digest, "trajectory_sha256": digest,
        "last_step":{"type":"integer","minimum":0},
        "segments_sha256":{"type":"array","minItems":1,"maxItems":1,"items":digest},
    },required=["ensemble_sha256","trajectory_sha256","last_step","segments_sha256"]) | {
        "description":"Use collect.interface_inputs from GROMACS, not the unverified plan. Keep each seed's binding for complete transferred XTC/TRR and input GRO; verify ensemble comparability separately."
    }
    monomer_state = object_schema({
        "charge": {"type":"integer"}, "spin": {"type":"integer","minimum":0},
    }, required=["charge","spin"])
    atom_index = {"type": "integer", "minimum": 0}
    indices = {"type": "array", "items": atom_index, "minItems": 1}
    edges = {"type": "array", "items": {"type": "number"}, "minItems": 2}
    atom_group: JsonDict = {
        "oneOf": [
            {**indices, "uniqueItems": True},
            object_schema({
                "atom_name": {"type": "string", "minLength": 1},
                "residue_name": {"type": "string", "minLength": 1},
                "element": {"type": "string", "minLength": 1},
                "expected_count": {"type": "integer", "minimum": 1},
            }) | {"anyOf": [{"required": ["atom_name"]}, {"required": ["element"]}]},
        ],
        "description": "Indices or an exact, case-sensitive match on all supplied parsed topology labels. For AIMD or embedded LAMMPS use element only. Validate with expected_count. Auto omits resolved lists above 128 sites; use response_detail=full for all indices.",
    }
    embedded_dump = {
        "required":["native"],
        "properties":{"native":{"required":["order_from_dump"],"properties":{
            "engine":{"enum":["lammps_real","lammps_metal"]},
            "order_from_dump":{"const":True},
        }}},
        "not":{"required":["topology"]},
    }
    pressure_file = object_schema({
        "path":{"type":"string","minLength":1},
        "expected_sha256":digest,
        "source_edr_sha256":digest | {"description":"Upstream GROMACS EDR digest from analysis_result.transport_inputs; requires the corresponding XVG expected_sha256. Shared EDR exports are not independent runs."},
        "window_ps":{**edges,"maxItems":2},
    },required=["path"])
    site_tracking = object_schema({
        "binding_index": indices["items"],
        "axis_index": {
            **atom_index,
            "description": "From the binding atom to this atom. Uses an explicitly connected molecule's bonded path, otherwise the shortest periodic image.",
        },
        "representative_pair": {
            **object_schema({
                "site_id": {"type": "string", "minLength": 1},
                "max_distance_nm": {"type": "number", "exclusiveMinimum": 0},
                "min_contact_nm": {
                    "type": "number", "exclusiveMinimum": 0,
                    "description": "Reject a guest contact below this distance to the retained substrate, environment, other guests or periodic copies. See snapshots[].site_tracking.pair_screen for a witness.",
                },
                "duplicate_rmsd_nm": {
                    "type": "number", "exclusiveMinimum": 0,
                    "description": "Optional geometry selection only. Keep the earliest eligible local guest pose within this ordered-atom RMSD, without permutation or guest rotation. Omit to preserve repeated observations.",
                },
                "substrate_indices": {**indices, "uniqueItems": True},
                "adsorbate_molecules": {**indices, "uniqueItems": True},
                "environment_molecules": {**indices, "uniqueItems": True},
                "elements": {"type": "array", "minItems": 1, "items": {"type": "string"}},
            }, required=["site_id", "max_distance_nm", "substrate_indices", "adsorbate_molecules", "elements"]),
            "description": "One observed pair per seed, from explicitly extracted frames at an unambiguous local site. Molecule indices refer to molecules, zero based. Provide all ordered element symbols and expected_ids. Coordinates in angstrom.",
        },
        "expected_atom_names": {"type": "array", "minItems": 1, "items": {"type": "string"}},
        "expected_ids": {
            "type": "array", "minItems": 1, "uniqueItems": True,
            "items": {"oneOf": [{"type": "integer"}, {"type": "string", "minLength": 1}]},
        },
        "sites": {
            "type": "array", "minItems": 1, "maxItems": 32,
            "items": object_schema({
                "site_id": {"type": "string", "minLength": 1},
                "binding_indices": {**indices, "maxItems": 4, "uniqueItems": True},
                "frame_indices": {**indices, "minItems": 3, "maxItems": 3, "uniqueItems": True},
                "outward_hint": {**edges, "minItems": 3, "maxItems": 3},
            }, required=["site_id", "binding_indices"]),
        },
    }, required=["binding_index", "expected_atom_names", "sites"])
    refs={k:{"type":"string"} for k in ("topology_ref","force_field_ref","method_profile_ref","sampling_ref")}
    samples={**edges,"minItems":1}
    dhdl_selection = {
        "expected_last_time_ps": {
            "type": "number",
            "description": "Check the final native XVG time before cropping. Printing precision cannot excuse a difference of half the final recording interval or more.",
        },
        "time_range_ps": {**samples, "minItems": 2, "maxItems": 2, "description":"Closed absolute ps interval. TI integrates to the boundaries; BAR and MBAR use measured samples only."},
        "max_sample_gap_ps": {"type": "number", "exclusiveMinimum": 0},
    }
    openmm_receipt = object_schema({
        "total_mass_da":{"type":"number","exclusiveMinimum":0,"description":"Manifest-bound sum of simulated masses for density. Never infer from element names."},
        "seeds":{"type":"array","minItems":1,"maxItems":8,"uniqueItems":True,"items":{"type":"integer","minimum":1}},
        "temperature":object_schema({
            "degrees_of_freedom":{"type":"integer"},
            "kelvin_per_kinetic_kj_mol":{"type":["number","null"],"exclusiveMinimum":0},
        },required=["degrees_of_freedom","kelvin_per_kinetic_kj_mol"]),
        "manifest_sha256":{"type":"string","pattern":"^[a-f0-9]{64}$"},
    },required=["seeds","temperature","manifest_sha256"])
    transport_signal = {"type": "array", "items": samples}
    current_contributors = {
        "type": "object", "minProperties": 2, "maxProperties": 32,
        "additionalProperties": transport_signal,
    }
    limits={**edges,"minItems":3,"maxItems":3,"description":"Mean minimum, mean maximum, max absolute half-window drift"}
    cv_pair = {**edges, "maxItems": 2}
    paired_samples = {"type": "array", "items": cv_pair, "minItems": 1, "maxItems": 100000}
    surface_trace = {
        "path": {"type": "string"},
        "continuations": {"type": "array", "items": {"type": "string"}, "maxItems": 31},
        "time_unit": {"enum": ["fs", "ps", "ns"]},
    }
    temperature = {"type": "number", "exclusiveMinimum": 0}
    lammps_production = object_schema({
        "units":{"enum":["real","metal"]},
        "dt":{"type":"number","exclusiveMinimum":0},
        "stage_steps":{"type":"array","minItems":2,"items":{"type":"integer","minimum":0}},
        "per_atom":{"type":"array","minItems":1,"items":{"type":"boolean"}},
        "restart":{"type":"boolean"},
        "periodic_3d":{"type":"boolean"},
        "fixed_cell":{"type":"boolean"},
        "deck_sha256":digest, "log_sha256":digest, "manifest_sha256":digest,
    },required=["units","dt","stage_steps","per_atom","restart","deck_sha256","log_sha256","manifest_sha256"])
    dump_segment = {
        "trajectory": {"type":"string", "minLength":1},
        "native": object_schema({
            "engine":{"enum":["lammps_real","lammps_metal"]},
            "dt":{"type":"number","exclusiveMinimum":0},
            "step_interval":{"type":"integer","minimum":1},
            "first_step":{"type":"integer","minimum":0},
        },required=["engine","dt","step_interval","first_step"]),
        "expected_last_step":{"type":"integer","minimum":0},
    }
    lammps_receipt = {"path":{"type":"string"},"column":{"type":"string"},"lammps_production":lammps_production}
    lammps_restarts = {"type":"array","minItems":1,"maxItems":15,
        "description":"Additional ordered LAMMPS project thermo_inputs with the same column and clock. All logs combined up to 32 MiB. Requires a shared step and agreeing selected value; does not establish checkpoint lineage.",
        "items":object_schema(lammps_receipt,required=list(lammps_receipt))}
    step_clock = object_schema({
        "dt_ps": {"type": "number", "exclusiveMinimum": 0},
        "origin_ps": {"type": "number"},
        "max_step_gap": {"type": "integer", "minimum": 1},
        "first_step": {"type": "integer", "description": "Optional expected first stored frame before discard. Reject loss of an initial segment."},
    }, required=["dt_ps", "origin_ps", "max_step_gap"])
    trr_current = object_schema({
        "coordinate":{"type":"string"}, "topology":{"type":"string"},
        "paths":{"type":"array","minItems":1,"maxItems":32,"items":{"type":"string"}},
        "step_clock":step_clock,
        "same_atom_order":{"const":True},
        "step_interval":{"type":"integer","minimum":1},
        "expected_sha256":object_schema({
            "coordinate":digest,"topology":digest,
            "paths":{"type":"array","minItems":1,"maxItems":32,"items":digest},
        },required=["coordinate","topology","paths"]),
        "by_molecule_type":{"type":"boolean","description":"Also sum currents by TOP molecule type, 2-32 types, at most 1 million type-frame vectors. Group auto terms are not single-ion self terms."},
        "expected_last_step":{"type":"integer"},
        "production_start_ps":{"type":"number","minimum":0},
    },required=["coordinate","topology","paths","step_clock","same_atom_order"]) | {
        "description":"Conductivity from all fixed atomic charges and measured periodic TRR velocities. A completed GROMACS pipeline with collect_current provides per-seed trr_current including ordered file digests. Confirm full-system GRO and preprocessed TOP order. Uniform steps, fixed box, up to 250000 unique observations and one matching overlap per boundary."
    }
    surface = object_schema({
        "axes": {"type": "array", "minItems": 2, "maxItems": 2, "items": object_schema({
            "name": {"type": "string", "minLength": 1, "description": "CV name or exact COLVAR column."},
            "unit": {"type": "string", "minLength": 1},
            "edges": {**edges, "maxItems": 257},
            "period": {"type": "number", "exclusiveMinimum": 0},
        }, required=["name", "unit", "edges"])},
        "windows": {"type": "array", "minItems": 2, "maxItems": 32, "items": object_schema({
            "center": cv_pair,
            "k": {**cv_pair, "items": {"type": "number", "exclusiveMinimum": 0}},
            "temperature_k": temperature,
            "samples": paired_samples,
            "colvar": object_schema(surface_trace, required=["path", "time_unit"]),
        }, required=["center", "k"]) | {"oneOf": [{"required": ["samples"]}, {"required": ["colvar"]}]}},
        "reweight": object_schema({
            "samples": paired_samples,
            "rbias_kj_mol": samples,
            "temperature_k": temperature,
            "colvar": object_schema(surface_trace | {
                "bias": {"type": "string", "description": "PLUMED rbias column containing V-c(t)."},
                "energy_unit": {"enum": ["kJ/mol", "kcal/mol"]},
            }, required=["path", "time_unit", "bias", "energy_unit"]),
        }) | {"oneOf": [{"required": ["samples", "rbias_kj_mol"]}, {"required": ["colvar"]}]},
        "reference_cell": {**indices, "minItems": 2, "maxItems": 2},
    }, required=["axes"]) | {"oneOf": [{"required": ["windows"]}, {"required": ["reweight"]}]}
    thermo=object_schema({"time_ps":edges,"temperature_k":edges,"pressure_bar":edges,"potential_kj_mol":edges,"potential_limits":limits,"temperature_limits":limits,"pressure_limits":limits,
        "weighting":{"enum":["saved_frames","elapsed_time"],"description":"Default saved_frames. Elapsed time integrates left-held observations and compares equal-duration halves."},
        "elapsed_blocks":{"type":"integer","minimum":2,"maximum":32,"description":"Optional elapsed-time block count for thermodynamic SEM; assumes block independence."},
    },required=["time_ps","temperature_k","pressure_bar","temperature_limits","pressure_limits"])
    return [
        _aimd_tool(),
        ToolSpec(
            name="md_analysis_bias",
            description="1D PMF or two-CV free-energy surface from equilibrated samples. Use harmonic umbrella windows (k in kJ/mol/CV²) or Metadynamics with rbias=V-c(t) in kJ/mol. Use consistent CV units.",
            input_schema=object_schema({
                **refs,"edges":edges,"temperature_k":temperature,
                "project_root": {"type": "string", "minLength": 1},
                "execute": {"type": "boolean", "default": False},
                "report": object_schema({
                    "destination": {"type": "string", "minLength": 1},
                    "compact": {"type": "boolean", "default": False},
                }, required=["destination"]) | {"description": "Optional PMF profile or surface bundle (PNG, CSV and analysis JSON; editable ScientificPlot for 1D) in a new project directory. Requires project_root, execute=true and CV units. Compact returns summary plus any requested restart state."},
                "surface": surface | {"description": "Two-axis histogram with separable harmonic MBAR windows or corrected bias per observed CV pair. Optional blocks use a common reference_cell."},
                "period":{"type":"number","exclusiveMinimum":0,"description":"Wrap samples into one full period. Use shortest harmonic distances and check overlap across seam."},
                "cv_unit":{"type":"string","minLength":1},
                "topology":{"type":"string"},"distance_pair":{**indices,"minItems":2,"maxItems":2},
                "time_range_ps":{**edges,"maxItems":2,"description":"Inclusive analysis interval after equilibration."},
                "min_overlap":{"type":"number","minimum":0,"maximum":1},
                "estimator":{"enum":["wham","mbar"],"description":"Harmonic windows only for MBAR. WHAM is the default. Unbinned MBAR requires PyMBAR and up to two million reduced-energy entries per solve."},
                "replica_pmf_tolerance_kj_mol":{"type":"number","minimum":0,"description":"Optional range tolerance across replica PMFs aligned to the reference bin. Reports contiguous supported_bin_ranges and reference_interval with full replica and requested block support."},
                "overlap_only": {
                    "type": "boolean",
                    "description": "Harmonic WHAM preflight. Return per-replica overlap gaps, zero-based input window indices and candidate centers without solving a PMF.",
                },
                "trajectory_windows": {
                    "type": "array", "minItems": 2, "maxItems": 128,
                    "description": "Ordered XTC/TRR segments per harmonic center (nm), k in kJ/mol/nm². Supply common topology, zero-based distance_pair and time_range_ps. Pass OpenMM bias_window records unchanged.",
                    "items": object_schema({
                        "path": {"type": "string"},
                        "continuations": {"type": "array", "maxItems": 31, "items": {"type": "string"}},
                        "openmm_source": object_schema(
                            {
                                name: {"type": "string", "pattern": "^[0-9a-f]{64}$"}
                                for name in ("atom_order_sha256", "ensemble_sha256", "window_sha256")
                            } | {"seed": {"type": "integer", "minimum": 1, "maximum": 2147483647}},
                            required=["atom_order_sha256", "ensemble_sha256", "window_sha256"],
                        ) | {"description": "Pass the complete OpenMM bias_window unchanged, including step_clock, step_interval and expected_last_step. Checks atom order, force-field sources, cutoff, pressure, restraint, sampling clock and (when present) seed. Do not share seeds between independent replica grids."},
                        "segment_sha256": {
                            "type": "array", "minItems": 1, "maxItems": 32,
                            "items": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                            "description": "Expected digests of path followed by continuations, in order.",
                        },
                        "distance_pair": {**indices, "minItems": 2, "maxItems": 2, "description": "Restrained pair. Must match the analysis pair in either order."},
                        "step_interval": {"type": "integer", "minimum": 1},
                        "step_clock": step_clock | {
                            "description": "Check every stored time against origin_ps + dt_ps * step before selecting frames. Use this clock for sampling diagnostics.",
                        },
                        "expected_last_step": {"type": "integer"},
                        "temperature_k": temperature, "cv_unit": {"type": "string"},
                        "center": {"type": "number"}, "k": {"type": "number"},
                    }, required=["path", "center", "k"]),
                },
                "colvar":object_schema({"path":{"type":"string"},"continuations":{"type":"array","maxItems":31,"items":{"type":"string"},"description":"Ordered restart files with matching time, CV and rbias over any overlap."},"cv":{"type":"string"},"cv_unit":{"type":"string"},"bias":{"type":"string","description":"PLUMED rbias column"},"energy_unit":{"enum":["kJ/mol","kcal/mol"]},"time_unit":{"enum":["fs","ps","ns"]}},required=["path","cv","cv_unit","bias","energy_unit","time_unit"]),
                "colvar_windows":{"type":"array","minItems":2,"maxItems":64,"items":object_schema({
                    "path":{"type":"string"},"continuations":{"type":"array","maxItems":31,"items":{"type":"string"}},
                    "cv":{"type":"string"},"time_unit":{"enum":["fs","ps","ns"]},
                    "center":{"type":"number"},"k":{"type":"number","exclusiveMinimum":0},
                    "temperature_k": {"type": "number", "exclusiveMinimum": 0},
                    "cv_unit": {"type": "string"},
                },required=["path","cv","time_unit","center","k"])},
                "colvar_segment_state": {
                    "type": "object",
                    "description": "Opt-in reuse of closed COLVAR segments, sampling diagnostics and compatible WHAM histograms. Pass {} initially. Time units apply to the entire series. The complete clock must be uniform across continuations, including cached rows.",
                },
                "colvar_state_encoding": {
                    "enum": ["json", "gzip_base64"],
                    "description": "Optional compact transport of COLVAR segment state. Return the complete packed object on a subsequent request. Default json.",
                },
                "blocks":{"type":"integer","minimum":2,"maximum":32,"description":"Equal contiguous blocks per series. Repeated WHAM/MBAR grids report within-replica PMF block spans and last minus first differences relative to the reference bin. Replica tolerance compares whole grids only. SEM assumes independent blocks."},
                "reference_bin":{"type":"integer","minimum":0,"description":"Required with blocks. Estimate SEM of each PMF difference to this zero-based bin."},
                "contrast_path_bins": {**indices, "minItems": 2, "description": "Ordered contiguous zero-based bins for endpoint difference and path maximum above the first bin. May cross the seam on a periodic grid."},
                "contrast_bootstrap": object_schema(
                    {
                        "draws": {"type": "integer", "minimum": 32, "maximum": 256},
                        "seed": {"type": "integer", "minimum": 0, "maximum": 4294967295},
                    },
                    required=["draws", "seed"],
                ) | {"description": "One harmonic grid and a contrast path. Resample complete contiguous blocks independently in each window; requires 4-32 blocks."},
                "windows":{"type":"array","items":object_schema({"temperature_k":{"type":"number","exclusiveMinimum":0},"cv_unit":{"type":"string"},"center":{"type":"number"},"k":{"type":"number"},"samples":samples},required=["center","k","samples"])},
                "metadynamics":object_schema({"samples":samples,"rbias_kj_mol":samples},required=["samples","rbias_kj_mol"]),
            },required=["temperature_k"]) | {"oneOf": [{"required": ["edges"]}, {"required": ["surface"]}]},
            handler=md_analysis_bias,
            annotations={"readOnlyHint": False, "destructiveHint": False, "openWorldHint": False},
        ),
        ToolSpec(
            name="md_analysis_interface",
            description="中心水与周围水簇相互影响: 按回执重取冻结水簇 (shell.water_cluster), 三份日志复核见 MD Skill frozen-water-environment.md。全盒水分子邻居变化筛查、选候选中心 (water_neighbor_scan)。轨迹抽帧: 标记进过固定选区的水分子、薄层进出区间, 导出周期盒与整分子结构。径向分布首峰后极小值、配位数与第一水合层半径诊断 (rdf.first_minimum)。按水氧追踪阳离子周围初始水合层成员首次离开与再入、第一层水分子驻留时间 (detail=rdf, rdf_sites.neighbor_exchange), 区别于最近水排名变化。离子近邻、完整水分子与量化候选, 可固定同一对水 (shell.nearest_water, PySCF)。氢键驻留与几何阈值 (detail=hydrogen)。固定水对前后两帧的坐标可与存档单点核对, 冻结能量另由 chem_compute_campaign_plan_followups 的 md_frozen_pair 回读。Read ordered local trajectories with coordinates and periodic box on every record. XTC/TRR or native formats. LAMMPS full and bulk MSD uses xu, xsu or complete image flags without nearest-image aliasing. Only plain wrapped Cartesian restart overlaps can match periodic images, counted in lammps_type_evidence.periodic_restart_frames. Right-handed triclinic or changing cell, one surface layer, normal a cross b. Zero-based indices and frames. Atomic C/N density, SEM, survival, laboratory and nonaffine MSD (detail=msd for bulk tracer atoms without a surface), optional RDF, orientation, fit and H bonds. discard_ps is absolute start time.",
            input_schema=object_schema(
                {
                    "project_root": {"type":"string","minLength":1},
                    "execute": {"type":"boolean","default":False},
                    "profile_report": object_schema({
                        "destination":{"type":"string","minLength":1},
                        "label":{"type":"string","minLength":1,"maxLength":80},
                        "save_resume_state":{"type":"boolean","default":False,"description":"For successful XTC/TRR streaming analyses, save the full packed checkpoint (32 MiB before compression) in the report and return resume_file instead of inline state."},
                        "export_snapshots":{"type":"boolean","default":False},
                        "snapshot_molecule_role":{"const":"reference","description":"Explicit comparison only: allow a different complete molecule. By default a molecular slab event requires an entered or left group and checks its selected endpoint(s). Legacy or non-slab references have no event verification."},
                        "snapshot_molecule_ids":{**indices,"uniqueItems":True,"description":"With export_snapshots and extract_turnover, additionally write a nonperiodic whole molecule extxyz (angstrom). Copy one complete group of ordered particle IDs from slab_exchange changes entered or left. Periodic snapshot and static_geometry_format still cover the entire box."},
                        "static_geometry_format":{"enum":["vasp","cp2k","qe"],"description":"With export_snapshots, also publish one geometry per selected frame (max 128 per run). Not an input deck or computed label."},
                        "vasp_species_order":{"type":"array","items":{"type":"string","minLength":1},"minItems":1,"maxItems":118,"uniqueItems":True,"description":"Required for VASP only, group sites stably in this species order and record both permutations."},
                        "snapshot_elements":{"type":"array","minItems":1,"items":object_schema({
                            "residue_name":{"type":"string","minLength":1},
                            "atom_name":{"type":"string","minLength":1},
                            "element":{"type":"string","pattern":"^[A-Z][a-z]?$"},
                        }, required=["residue_name","atom_name","element"]),
                        "description":"Fresh classical extracts only. Map every distinct parsed residue and atom name pair to a physical element. Required for XTC/TRR and DCD. LAMMPS uses checked elements directly."},
                    }, required=["destination"]) | {"description":"Optional new directory for reduced profiles, density, MSD, hydrogen or bulk RDF CSV, PNG and editable plots. Requires project_root and execute=true. Supply label for a fresh trajectory. In detail=msd only tracer MSD plots, CSV and profiles are produced. Snapshots require all atoms in explicit extracts. Classical snapshots use a fresh project topology only."},
                    "saved_profiles": {"type":"array","minItems":1,"maxItems":4,
                        "items":object_schema({
                            "label":{"type":"string","minLength":1,"maxLength":80},
                            "path":{"type":"string","minLength":1},"sha256":digest,
                        },required=["label","path","sha256"]),
                        "description":"Instead of trajectories, compare digest-pinned reduced profiles or saved interface results inside project_root. First condition is the reference; does not imply independent replicas."},
                    "profile_weighting":{"enum":["frame","elapsed"],"default":"frame"},
                    "profile_alignment":{"type":"boolean","description":"With full alignment and profile_report, retain RMSD by physical time and RMSF by fit atom. Also set on saved_profiles to review pinned runs or replot without trajectories. Each run uses its own first frame; check topology identity."},
                    "profile_rdf_progress_nm":{**edges,"minItems":2,"maxItems":2,"description":"Two existing shell edges. With saved_profiles pointing to bulk RDF report manifest.json receipts (save_resume_state=true), compare cumulative and per-segment shell g(r) and coordination up to the outer edge. Uses frame or elapsed weighting; never reads trajectories."},
                    "profile_hydrogen_pair":{**indices,"minItems":2,"maxItems":2,"uniqueItems":True,"description":"Zero-based D,H. Pool occupied D-H-A origins over all measured acceptors within each run. Same-acceptor survival and intermittent correlation only. Requires saved lag counts. Alternative to profile_hydrogen_triple."},
                    "profile_hydrogen_triple":{**indices,"minItems":3,"maxItems":3,"uniqueItems":True,"description":"Zero-based D,H,A in a hydrogen report. For multiple triples select one or request profile_hydrogen_pair. All measured triples retained for replay."},
                    "profile_residence_marker":{"enum":["C","N"],"description":"Compare all-origin residence within matching outer edges. Uses measured counts from residence_lag_frames (density) or max_lag_frames (full)."},
                    "profile_layer_cn_nm":{**edges,"minItems":2,"maxItems":2,"description":"Compare C-N lateral or clipped slab RDF and coordination in one original surface layer. Requires full layer_rdf_edges_nm observations in fresh or archived profiles."},
                    "profile_edges_nm":{**edges,"description":"Merge whole measured layers or RDF shells only, preserving outer edges."},
                    "single_run_sem":{"enum":["block","autocorrelation"],"default":"block","description":"Autocorrelation requires measured diagnostics on native frame bins. Multi-seed SEM always compares replica means."},
                    "paths": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                    "openmm_binding": openmm_binding, "gromacs_binding": gromacs_binding,
                    "seed": {"type":"integer","minimum":1,"description":"First replica seed, required with replicas."},
                    "thermo":thermo,
                    "topology_symbols":{"type":"array","minItems":1,"items":{"type":"string","minLength":1},
                        "description":"Ordered physical elements for XTC/TRR detail=msd or rdf. Overrides inferred labels, not masses. Must agree with nearest_water.symbols and bound OpenMM atomic numbers."},
                    "fixed_molecule": object_schema({
                        "center": atom_index,
                        "charge": {"type": "integer"},
                        "spin": {"type": "integer", "minimum": 0, "description": "2S of isolated molecule."},
                        "equilibrated_after_ps": {"type": "number"},
                        "cutoff_angstrom": {"type": "number", "exclusiveMinimum": 0,
                            "description": "md_interface contact count only, never crops the molecule."},
                    }, required=["center"]) | {"description": "固定分子跨帧提取。One molecular MSD run: extract the whole bonded group containing this global atom, without any radius or nearest-water ranking. Optional isolated PySCF bridge_batch draft requires confirmed elements and all four explicit fields. Supply actual source gate per item after review. No execution."},
                    "shell":object_schema({
                        "water_cluster": object_schema({
                            "compare_prior": object_schema({
                                "handoff":{"type":"object","description":"Original water_cluster.handoff in nm. Output files ignored."},
                                "tolerance_nm":{"type":"number","minimum":0},
                            },required=["handoff","tolerance_nm"]) | {
                                "description":"旧水簇构型复核。For a complete handoff compare all center-relative atom vectors "
                                "after whole-molecule imaging. Require matching topology, IDs, elements, charge and spin. "
                                "Geometry only; check the original log separately, no energy transfer."},
                            "nearest_oxygen_count": {"type":"integer","minimum":1,
                                "description":"Select N whole waters by minimum-image center-to-oxygen distance per frame. No oxygen_ids. Optional radius_nm caps oxygen distance; without it search within half the minimum cell height. Exact ties by first particle ID."},
                            "oxygen_ids": {"type":"array","items":atom_index,"uniqueItems":True,"minItems":1,
                                "description":"Zero-based global water oxygen IDs, excluding the center molecule. All must be complete H2O in this shell by nearest atom."},
                            "charge": {"type":"integer","description":"Total isolated cluster charge, not the dimer charge."},
                            "spin": {"type":"integer","minimum":0,"description":"Total isolated cluster 2S."},
                            "equilibrated_after_ps": {"type":"number"},
                        }) | {"oneOf":[{"required":["oxygen_ids"]},{"required":["nearest_oxygen_count"]}],
                              "description":"固定多颗整水量化簇或按氧距离取最近几颗水。Molecular MSD extracts or both RDF last_exit_frames with extract_turnover, a complete molecular partition and fixed oxygen_ids. Use verified OpenMM elements or topology_symbols. Return center plus exactly these whole waters in the shell's periodic images; no partial selection. Explicit cluster state and window enable an isolated md_interface handoff preview."},
                        "nearest_water": object_schema({
                            "scan_changes": {"type":"boolean","description":"List water_shell_events.changes over distinct extracted observations: compare nearest-atom and center-to-oxygen ranking and membership, independent of fixed_oxygen_id. Copy one turnover_frames pair to extract_turnover."},
                            "fixed_oxygen_id": atom_index | {
                                "description":"Override nearest ranking with one complete partner water by zero-based global oxygen ID. Must be in the shell by any atom. No fallback or radius change; check selection and status on each frame."},
                            "symbols": {"type":"array","minItems":1,"items":{"type":"string","minLength":1},
                                "description":"Confirmed elements of the entire topology in particle order, unless verified by OpenMM."},
                            "frozen_monomers": object_schema({
                                "center":monomer_state, "water":monomer_state,
                            },required=["center","water"]) | {
                                "description":"Optional frozen monomer PySCF handoffs at the same dimer coordinates. Explicit charge and spin (2S) for each; center must have multiple atoms. No energy calculation or counterpoise correction."},
                            "charge": {"type":"integer","description":"Total charge of the isolated center + one water."},
                            "spin": {"type":"integer","minimum":0,"description":"2S of that cluster, not multiplicity."},
                            "equilibrated_after_ps": {"type":"number","description":"User-declared start of the retained window in ps."},
                        }) | {"description":"Molecular MSD extracts only. Two frames also return water_shell_change: all H2O entering, leaving or retained by particle ID and center-O distance changes (nm). Closest complete H2O by nearest atom within radius; exact ties by lowest first particle ID. Copy shell.nearest_water.handoff to md_interface for an isolated PySCF candidate. Never executes it."},
                        "center":{"type":"integer","minimum":0,"description":"Zero-based center. Any atom within radius includes its whole molecule. For XTC/TRR detail=msd with extract and a complete molecular partition, indexed_snapshots[].shell is a finite cluster including the center molecule, in topology order (nm). Otherwise requires a surface atom, complete molecules and stride=1. Density mode reports exchange between saved observations and time-weighted C/N shell exposure."},"radius_nm":{"type":"number","exclusiveMinimum":0}},required=["center"]) | {
                        "anyOf":[{"required":["radius_nm"]},{"required":["water_cluster"],
                            "properties":{"water_cluster":{"required":["nearest_oxygen_count"]}},
                            "not":{"required":["nearest_water"]}}],
                    },
                    "replicas": {
                        "type": "array", "maxItems": 63,
                        "description": "Independent repeats with common topology and selections, optionally with separate observation grids and final steps. Do not reuse segments or identical sampled coordinate and cell sequences across replicas, even after resegmentation. Supply each OpenMM receipt separately. MSD checks the first 32 selected XTC/TRR frames for shifted or regularly subsampled copies of a whole first block. No match does not establish independence.",
                        "items": object_schema(
                            {
                                "paths": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                                "openmm_binding": openmm_binding, "gromacs_binding": gromacs_binding,
                                "seed": {"type": "integer", "minimum": 1},
                                "thermo": thermo,
                                "expected_last_step": {"type": "integer", "description": "Override the requested final integrator step for this replica."},
                                "extract": {**indices, "minItems": 0, "description": "Override requested frames for this seed. Use [] to skip its extraction."},
                                "time_grid": object_schema(
                                    {
                                        "sampling_tick_ps": {"type": "number", "exclusiveMinimum": 0},
                                        "max_interval_ps": {"type": "number", "exclusiveMinimum": 0},
                                    },
                                    required=["sampling_tick_ps", "max_interval_ps"],
                                ),
                            },
                            required=["paths", "seed"],
                        ),
                    },
                    "replica_workers": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 4,
                        "description": "Density only for parallel reads. Process independent replicas with up to this many workers. Default 1.",
                    },
                    "residence_lag_frames":{"type":"integer","minimum":1,"maximum":1024,"description":"Density only, uniform XTC/TRR. C and N within outer edges at retained origins. Continuous checks every recorded frame including between retained endpoints. Intermittent allows returns. No MSD. Up to 500000 lag-site pairs and 100 million site and lag operations per read."},
                    "max_lag_frames":{"type":"integer","minimum":1,"description":"Full only; use residence_lag_frames in density for survival without MSD. Retained origins and lags after stride. Within outer edges require all recorded frames for continuous survival or endpoints only for intermittent_all_origins. Lateral MSD uses all selected atoms."},
                    "topology": {"type": "string", "minLength": 1, "description": "XTC/TRR needs a matching ordered topology (e.g. GRO); trajectory coordinates and topology_symbols alone do not establish atom identity. Required for trajectory reads except AIMD or LAMMPS native.order_from_dump. Replicas must preserve element order and declared LAMMPS atom types."},
                    "discard_ps": {"type": "number", "description": "Inclusive lower time bound in ps. XTC/TRR compare at the decoded timestamp precision before applying stride."},
                    "stride": {"type": "integer", "minimum": 1},
                    "isolate_failures":{"type":"boolean","description":"Retain valid per-seed results after input errors. Keep earlier retry state separately marked for failed replicas; incomplete ensembles have no aggregate."},
                    "native":object_schema({"expected_id_type_sha256": digest | {"description":"LAMMPS project interface_inputs: compare all dump IDs and types against the prepared data in ascending ID order."},"order_from_dump":{"const":True,"description":"LAMMPS only, omit topology. Require stable positive IDs and element or type with explicit type_symbols for all atoms in every frame. Ascending ID order. No residue labels or bonds inferred."},"check_header":{"type":"boolean","description":"Check DCD header frame spacing against dt times step_interval."},"engine":{"enum":["openmm","lammps_real","lammps_metal"]},"dt":{"type":"number","exclusiveMinimum":0,"description":"Integrator timestep in ps for OpenMM DCD or LAMMPS metal, fs for LAMMPS real."},"topology_symbols":{"type":"array","items":{"type":"string"},"description":"LAMMPS only. Explicit element sequence in topology order when GRO names are ambiguous."},"type_symbols":{"type":"array","items":{"type":"string"},"description":"LAMMPS elements in type order starting with type 1. Distinct types with the same element retain their own identity."},"step_interval":{"type":"integer","minimum":1},"first_step":{"type":"integer"}},required=["engine","dt","step_interval","first_step"]),
                    "sampling_diagnostics":{"type":"boolean","description":"Full mode only. Estimate per-bin autocorrelation, effective samples, correlated SEM and block-size sensitivity."},
                    "aimd":object_schema({"frame_interval_fs":{"type":"number","exclusiveMinimum":0,"description":"One periodic extxyz or XDATCAR per replica, or ordered MLMD trajectory_segment_extxyz files with consistent trajectory, parent, model and no missing or repeated steps. Embedded topology, Angstrom. Declare spacing in fs. Check aimd_step/aimd_time_fs, md_step/md_time_ps or md_step/time_fs and any MD seed before cropping. Checkpoint lineage not verified."},"step_interval":{"type":"integer","minimum":1},"first_step":{"type":"integer"},"first_time_ps":{"type":"number"}},required=["frame_interval_fs","first_step","step_interval"]),
                    "growing":{"type":"boolean","description":"For density, append ordered XTC/TRR segments per replica. Only the last may grow. Its consumed prefix is verified by SHA-256. Omit missing state to rebuild."},
                    "precision":object_schema({"min_blocks":{"type":"integer","minimum":2},"max_sem_mol_L":{"type":"number","minimum":0},"max_half_drift_mol_L":{"type":"number","minimum":0}},required=["min_blocks","max_sem_mol_L","max_half_drift_mol_L"]),
                    "transport_fit_ps":{**edges,"maxItems":2,"description":"Start/end lag ps for continuous residence and descriptive survivor-conditioned lateral MSD slopes. Paired slope differences require matching observed lag support. Retain signed slopes rather than pooling positive candidates alone. Uses saved frames before stride."},
                    "detail":{"type":"string","enum":["full","density","msd","rdf","hydrogen","alignment"],"description":"For standalone chunked alignment use XTC/TRR with alignment and optional molecules, no surface groups. For hydrogen-bond residence without a surface choose hydrogen with hbonds and stride 1. Supply a time grid for XTC/TRR only. Native and AIMD use their declared frame spacing. Bulk RDF with rdf_sites and rdf_edges_nm requires no surface. XTC/TRR streams; native DCD, LAMMPS and AIMD inputs use bounded full reads up to five million atom positions before cropping. For bulk self MSD use msd with either msd_directional.mobile_atoms or molecules for mass-weighted centers; omit surface, carbon, nitrogen and edges. Default full. Native and AIMD accept full, rdf, msd or hydrogen. Density streams XTC/TRR with complete-block SEM, pending counts and resume_state."},
                    "resume_file":object_schema({"path":{"type":"string","minLength":1},"sha256":digest},required=["path","sha256"]) | {
                        "description":"Use the prior profile_report.resume_file with project_root, the full ordered XTC/TRR paths and matching settings. No inline checkpoint in this mode. To commit progress set profile_report.save_resume_state=true in a new report and execute=true."},
                    "resume_state":{"type":"object","description":"Streaming XTC/TRR only. Pass the prior state with ordered paths and unchanged declared references, unpacked or packed. Multiple replicas require a state map keyed by seed. States without cadence or sampled_geometry_sha256 require one replay. recovery.replayed_time_ps covers newly processed complete frames before discard and stride, or null if none."},
                    "resume_encoding":{"enum":["json","gzip_base64"],"description":"Streaming XTC/TRR only. Set to gzip_base64 to pack the outgoing resume state for transport. Default json."},
                    "resume_response": {
                        "enum": ["full", "delta"],
                        "description": "Streaming XTC/TRR only. Return changed per-replica states and removed seeds against the supplied resume_state. Single-run state is omitted only when unchanged.",
                    },
                    "chunk_frames": {"type":"integer","minimum":1,"maximum":65536,"description":"Maximum raw XTC/TRR frames per read, default 256."},
                    "step_interval": {"type":"integer","minimum":1,"description":"Validate saved integrator step spacing including restart overlaps."},
                    "surface_motion": {"type": "boolean", "description": "Track the selected reference plane's periodic fractional height and candidate nonaffine normal displacement; requires stride=1."},
                    "step_clock": step_clock | {
                        "description": "Check each XTC/TRR timestamp against origin_ps + dt_ps * step at stored precision, including before discard. Use verified steps for frame times, lag fits and window replay. Raw times must still increase. Variable cadence needs sampling_tick_ps and max_interval_ps.",
                    },
                    "expected_last_step": {"type":"integer","description":"Reject an incomplete production trajectory."},
                    "block_frames": {"type": "integer", "minimum": 1},
                    "joint_blocks": {"type": "boolean", "description": "Full with stride 1 returns C/N block moments and source identities. Density with a declared tick grid returns resumable elapsed joint moments."},
                    "joint_contact_nm": {"type": "number", "exclusiveMinimum": 0, "description": "Same-layer C/N 3D minimum-image contact cutoff. Requires joint_blocks and an explicit time grid; reports contact-conditioned observables."},
                    "stream_joint_residence": {
                        "type": "boolean",
                        "description": "Density only. With joint_blocks and a tick grid, retain continuous jointly occupied spells across segments.",
                    },
                    "charge_profile": object_schema(
                        {"charges_e": samples, "source_ref": {"type": "string", "minLength": 1},
                         "lammps_q":{"const":True,"description":"Native LAMMPS real/metal full only. Use recorded q in e on every frame, sorted by atom ID. No concurrent charge source. Limit one million retained atom frames."},
                         "processed_top":object_schema({
                             "path":{"type":"string","minLength":1},
                             "coordinate_sha256":digest,"topology_sha256":digest,
                             "same_atom_order":{"const":True},
                         }, required=["path","coordinate_sha256","topology_sha256","same_atom_order"]) | {
                             "description":"Use project_root, the matching GRO as topology and this preprocessed TOP for neutral static force-field charges. Confirm complete XTC/TRR atom order including recorded virtual-site positions. No site reconstruction, time-dependent or alchemical charges."
                         },
                         "time_dependent": object_schema({
                             "atom_indices": indices,
                             "time_ps": samples,
                             "charges_e": {"type": "array", "minItems": 2, "items": samples},
                         }, required=["atom_indices", "time_ps", "charges_e"]),
                         "electrode_atoms": indices | {"description": "The electrode atom indices for slab charge compensation. Use the same topology order as charges_e."}},
                    ) | {"oneOf":[
                        {"required":["charges_e","source_ref"],"not":{"anyOf":[{"required":["processed_top"]},{"required":["lammps_q"]}]}},
                        *[{"required":[source],"not":{"anyOf":[{"required":[k]} for k in ("charges_e","source_ref","time_dependent",other)]}}
                          for source,other in (("processed_top","lammps_q"),("lammps_q","processed_top"))],
                    ]},
                    "charge_segment_page": object_schema(
                        {
                            "offset": {"type": "integer", "minimum": 0},
                            "limit": {"type": "integer", "minimum": 1, "maximum": 32},
                        },
                        required=["offset", "limit"],
                    ) | {
                        "description": "Density with charge_profile. Read frame-weighted charge profiles for up to 32 segments from segment checkpoints. Offset is zero-based.",
                    },
                    "surface": indices,
                    "carbon": indices,
                    "species":{"type":"array","minItems":1,"description":"Stride 1. Optional tips define water orientation. Condition resolves orientation and residence by coordination and supplied hydrogen bonds. In density mode supply condition, tips and a time grid.","items":object_schema({"name":{"type":"string"},"sites":indices,"tips":{"type":"array","items":{**indices,"minItems":2,"maxItems":2}},"condition":object_schema({"neighbors":indices,"cutoff_nm":{"type":"number","exclusiveMinimum":0}},required=["neighbors","cutoff_nm"])},required=["name","sites"])},
                    "nitrogen": indices,
                    "alignment": {
                        **indices,
                        "description": "Full or alignment analysis: equal-weight fit to the first retained frame. Supply a connected molecules bond graph containing all fit atoms for whole-molecule RMSD and RMSF. Otherwise use nearest images of the first fit atom.",
                    },
                    "water_neighbor_scan": object_schema({
                        "radius_nm":{"type":"number","exclusiveMinimum":0},
                        "limit":{"type":"integer","minimum":1,"maximum":10,"default":5},
                    },required=["radius_nm"]) | {
                        "description":"全盒水分子邻居变化候选。One molecular XTC/TRR detail=msd instead of extract; verified OpenMM elements or topology_symbols. Up to 50000 selected atom positions. Rank centers by O-O membership changes, not nearest rank. Replay examples[].turnover_frames with extract_turnover and shell.nearest_water.scan_changes."},
                    "slab_exchange": object_schema({
                        "axis":{"enum":["x","y","z"]},
                        "bounds_nm":{"type":"array","items":{"type":"number"},"minItems":2,"maxItems":2},
                        "basis":{"enum":["atom","molecule_marker","molecular_com"]},
                        "atom_indices":{**indices,"uniqueItems":True},
                    },required=["axis","bounds_nm","basis"]) | {
                        "description":"XTC/TRR detail=msd instead of extract. Fixed periodic slab [low,high) nm, orthorhombic box. Provide atom_indices for atom or one marker per declared molecule (e.g. oxygen); omit for bonded molecular_com. Up to 50000 selected atom positions. Changes between retained observations only. Copy changes[].turnover_frames to extract_turnover."},
                    "extract_times_ps": {
                        "type":"array","minItems":1,"maxItems":50000,"items":{"type":"number"},
                        "description":"按物理时刻抽取完整分子。Exact ps after discard and stride, in request order. Replaces extract or extract_turnover for one molecular XTC/TRR detail=msd with step_clock and step_interval. Multiple segments require a verified OpenMM or GROMACS binding. No nearest substitution.",
                    },
                    "extract_turnover": {
                        "type":"array","minItems":1,"maxItems":2,
                        "items":object_schema({
                            "seed":{"type":["integer","null"]},
                            "source_segment":atom_index,"source_frame":atom_index,"joined_frame":atom_index,
                            "time_ps":{"type":"number"},"segment_sha256":digest,"topology_sha256":digest,
                            "exit_context_sha256":digest,
                            "slab_event":object_schema({
                                "axis":{"enum":["x","y","z"]},
                                "bounds_nm":{**edges,"maxItems":2},
                                "basis":{"enum":["molecule_marker","molecular_com"]},
                                "atom_indices":{**indices,"uniqueItems":True},
                                "entered":{"type":"array","items":indices},
                                "left":{"type":"array","items":indices},
                                "joined_frames":{**indices,"minItems":2,"maxItems":2},
                                "times_ps":{**edges,"maxItems":2},
                            },required=["axis","bounds_nm","basis","entered","left","joined_frames","times_ps"]),
                        },required=["seed","source_segment","source_frame","joined_frame","time_ps","segment_sha256","topology_sha256"]),
                        "description":"Copy both rdf.last_exit_frames for the same XTC/TRR detail=rdf neighbor_exchange window and ordered segments. Or copy rdf.turnover_frames, water_shell_change.turnover_frames, water_shell_events.changes[].turnover_frames or slab_exchange.changes[].turnover_frames (before and/or after) instead of extract for one XTC/TRR detail=msd. Tracks the original source and exact time across changes in discard_ps or stride. No nearest substitution.",
                    },
                    "extract": {**indices, "description": "Zero-based selected frame indices. Density returns indexed raw frames without reconstructing continuous coordinates. Molecular MSD on TRR/XTC also returns whole_molecules (global particle_ids, bonded positions_nm, symbols only if verified against OpenMM atomic numbers)."},
                    "site_tracking": {
                        **site_tracking,
                        "description": "Full extract only, up to 4096 frame-site observations. Zero-based topology indices. Ordered names and optional LAMMPS IDs or atom serials. Use three ordered surface atoms and an outward hint for local coordinates in nm. No kinetic inference.",
                    },
                    "rebuild_changed":{"type":"boolean","description":"For density only. After checking revised sources, reuse the latest checkpoint within the unchanged prefix and replay the suffix. Requires unchanged analysis settings."},
                    "elapsed_window_ps": {
                        "type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "number"},
                        "description": "Density with explicit sampling grid. Return left-held moments clipped to these observed start/end times in ps.",
                    },
                    "elapsed_windows_ps": {
                        "type": "array", "minItems": 1, "maxItems": 16,
                        "items": {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "number"}},
                        "description": "Density. Query multiple left-held intervals on the explicit sampling grid. Reports replayed segments, decoded frames, closed-segment batch reads and time searches.",
                    },
                    "elapsed_rdf": {
                        "type": "boolean",
                        "description": "Density. Accumulate real-time weighted radial pair counts and coordination with the explicit sampling grid.",
                    },
                    "msd_block_max_lag_frames": {
                        "type": "integer", "minimum": 1, "maximum": 64,
                        "description": "Density with uniformly spaced frames. Compute laboratory and nonaffine MSD for within-block origins and lags below block_frames. Integrate minimum-image motion at all saved frames before stride. Lag spacing uses the verified step clock or the mean selected interval. Supply step_clock if rounding changes fit support.",
                    },
                    "msd_comparison": object_schema({
                        "shared_lags_only": {"type":"boolean","default":False,"description":"With basis and component, retain native curves and compare replica means only at exact common measured lags in ps. No interpolation. With multiple saved_profiles, msd_common_lags aligns conditions without pooling them. fit_ps refits within each condition on at least three shared replica lags."},
                        "fit_windows_ps": {"type":"array","minItems":2,"maxItems":16,
                            "items":{**edges,"maxItems":2,"items":{"type":"number","minimum":0}},
                            "description":"Compare declared lag windows on the same directional mean curve, including saved_profiles. window_sensitivity reports signed slopes, descriptive candidate D changes versus window 0 and log-log exponents; windows are not replicas."},
                        "fit_ps": {**edges,"maxItems":2,"description":"With basis and component, inspect a new lag window on measured mean MSDs, including saved_profiles. Signed slopes and log-log diagnostics only, no reconstructed block slope uncertainty or automatic diffusion coefficient."},
                        "basis": {"enum": ["lab", "nonaffine"]},
                        "component": {"enum": ["parallel", "normal", "total"]},
                        "marker": {"enum":["C","N"]},
                        "layer_nm": {**edges,"maxItems":2,"description":"One native layer specified by its exact edge pair."},
                        "cohort": {"enum":["survivors","initial"]},
                    }) | {
                        "oneOf":[{"required":["basis","component"]},{"required":["marker","layer_nm","cohort"]}],
                        "description": "Compare directional block MSDs by seed or use full transport_fit_ps to compare a layer's lateral MSD, including irregular observations. Equal-replica means on matched lag grids only. Optional fit_handoff and profile_report plots. Also works with saved_profiles.",
                    },
                    "msd_directional": object_schema({
                        "mobile_atoms": {**atom_group, "description": "Tracer atoms for block MSD; default carbon plus nitrogen in density mode. Atom self MSD, not molecular COM. " + atom_group["description"]},
                        "drift_atoms": {**atom_group, "description": "Subtract the mean displacement of disjoint reference atoms for the same lag pair. " + atom_group["description"]},
                        "fit_ps": {**edges, "maxItems": 2, "description": "Explicit lag window in ps for signed block slope and conditional uncertainty. Requires three or more sampled lags. With a verified clock, insufficient lag support preserves the MSD curve with block_msd.directional.fit_unavailable instead of fitting."},
                    }) | {"description": "With block MSD, return parallel, normal and total motion using each origin interface plane. Includes lab and nonaffine values."},
                    "observable_segment_page": object_schema(
                        {
                            "offset": {"type": "integer", "minimum": 0},
                            "limit": {"type": "integer", "minimum": 1, "maximum": 32},
                        },
                        required=["offset", "limit"],
                    ) | {"description": "Density with RDF or orientation. Read frame-weighted segment observables from checkpoints."},
                    "residence_events": {
                        "type": "object",
                        "properties": {
                            "kind": {"enum": ["joint", "hydrogen", "shell", "species"]},
                            "index": {"type": "integer", "minimum": 0},
                            "site_index": {"type": "integer", "minimum": 0},
                        },
                        "required": ["kind", "index"],
                        "description": "Density residence transition selection. Index follows hydrogen triples, shell molecules, spatial bins, or conditioned species. For species, site_index selects within its sites array.",
                    },
                    "residence_horizon_ps": {"type": "number", "exclusiveMinimum": 0, "description": "Density or hydrogen, including saved hydrogen triple profiles with entry follow-up. Query observed-entry survival and restricted mean residence at a common horizon in ps without replaying the source."},
                    "residence_event_page": object_schema(
                        {
                            "offset": {"type": "integer", "minimum": 0},
                            "limit": {"type": "integer", "minimum": 1, "maximum": 128},
                        },
                        required=["offset", "limit"],
                    ),
                    "response_detail":{"enum":["auto","compact","full"],"description":"Auto compacts full runs over 1024 frames unless snapshots were requested. Explicit compact omits extracted coordinates already exported to a report. For bridge replay request full."},
                    "molecule_blocks_sha256":{**digest, "description":"Keep the compact OpenMM template binding unchanged on all replicas. Required with molecule_blocks for alignment."},
                    "molecule_blocks": {
                        "type":"array","minItems":1,
                        "description":"For detail=msd or alignment of one molecule. Repeated centers from ordered TOP molecule blocks. Zero-based global start_index, local zero-based bonds; one positive mass per non-virtual atom in local order. Preserve the OpenMM handoff unchanged.",
                        "items": object_schema({
                            "name":{"type":"string","minLength":1},
                            "start_index":{"type":"integer","minimum":0},
                            "count":{"type":"integer","minimum":1},
                            "virtual_sites_local":{**indices,"description":"Only from the bound OpenMM handoff: zero-based, sorted zero-mass virtual sites. Included in TOP stride but excluded from COM masses and bonds."},
                            "bonds":{"type":"array","items":{**indices,"minItems":2,"maxItems":2}},
                            "masses_da":{"type":"array","minItems":1,"items":{"type":"number","exclusiveMinimum":0}},
                        }, required=["name","start_index","count","bonds","masses_da"]),
                    },
                    "molecules":{"type":"array","description":"Disjoint connected bond graphs or atom_index for monatomic ions. Provide masses in ascending atom index order for whole-molecule COM trajectories.","items":object_schema({"atom_index":{"type":"integer","minimum":0},"bonds":{"type":"array","minItems":1,"items":{**indices,"minItems":2,"maxItems":2}},"masses_da":{"type":"array","items":{"type":"number","exclusiveMinimum":0}}},required=["masses_da"])},
                    "orientation": {
                        "type": "array",
                        "description": "Directed pairs binned at the first atom. Full and density analyses use the reconstructed vector for endpoints in the same declared molecule; otherwise use the minimum image.",
                        "items": {**indices, "minItems": 2, "maxItems": 2},
                    },
                    "edges_nm": edges,
                    "rdf_edges_nm": edges,
                    "rdf_sites": object_schema({
                        "neighbor_exchange":{"type":"boolean","description":"XTC/TRR last observed exit (even without simultaneous entry) gives rdf.last_exit_frames for extract_turnover. First turnover also returns rdf.turnover_frames for extract_turnover. Track changes of atom identity inside the coordination cutoff around one reference. initial_neighbors follows initial markers through first exit, return and final presence (up to 128). Stride 1. XTC/TRR requires sampling_tick_ps=max_interval_ps. Omit both to use the fixed step_clock and step_interval of a bound GROMACS/OpenMM handoff. For LAMMPS use native with the exact step grid and stable atom IDs. Select one marker per molecule if intended. No interpolation or assumption of independent dwell times."},
                        "coordination_cutoff_nm":{"type":"number","exclusiveMinimum":0,"description":"Optional atom-neighbor histogram at a specified positive RDF edge. Inspect rdf.first_minimum.range_nm before choosing a radius; no automatic cutoff. Upper bound excluded except final edge. Includes zero counts, first retained frame and reference index per observed state."},
                        "reference":atom_group,
                        "neighbors":atom_group,
                    }, required=["reference","neighbors"]) | {
                        "description":"Bulk atom RDF: use disjoint or identical groups. Directed pairs excluding self, per-reference coordination, homogeneous instantaneous inverse-volume normalization. With an explicit time grid also return left-held elapsed weighting."
                    },
                    "layer_geometry":{"enum":["lateral","slab"],"description":"Default lateral. Slab uses 3D distances and clips shells at both layer boundaries."},
                    "sampling_tick_ps": {"type":"number","exclusiveMinimum":0,"description":"Optional explicit irregular time grid. Requires max_interval_ps and stride 1. All frames must resolve to distinct ticks before discard. H-bond lags refer to ticks. Frame summaries remain observation-weighted."},
                    "max_interval_ps": {"type":"number","exclusiveMinimum":0,"description":"Maximum admissible time gap on the declared tick grid."},
                    "layer_rdf_edges_nm": {**edges, "description":"Full detail only. Same-layer lateral C-N annuli from zero, nm. Includes intramolecular pairs."},
                    "hbonds": object_schema(
                        {
                            "triples": {
                                "type": "array",
                                "items": {**indices, "minItems": 3, "maxItems": 3},
                            },
                            "max_da_nm": {"type": "number", "exclusiveMinimum": 0},
                            "max_ha_nm": {"type": "number", "exclusiveMinimum": 0, "description": "Optional H-A limit in nm; specify D-A, H-A or both."},
                            "max_dh_nm": {"type": "number", "exclusiveMinimum": 0, "description": "Optional D-H integrity limit in nm for the supplied triples."},
                            "min_angle_deg": {"type": "number", "minimum": 0, "maximum": 180},
                            "dynamics_max_lag_frames": {"type":"integer","minimum":1,"description":"Opt in to continuous survival and intermittent correlations. With an explicit time grid, lags use time ticks. Density supports at most 128 ticks and 16384 triple-lags."},
                        },
                        required=["triples", "min_angle_deg"],
                    ) | {
                        "anyOf": [{"required": ["max_da_nm"]}, {"required": ["max_ha_nm"]}],
                        "description": "With detail=msd and shell.nearest_water use two extracts and no lags for water_shell_change per-water endpoint counts. With scan_changes=true, 2+ extracts (at most 4096 frame-triples) return water_shell_events.hydrogen_geometry: time, step, fixed-triple da_nm, angle_deg and present. Hydrogen-centered nearest D and A images for both the D-H-A angle and all inclusive cutoffs. Density detail reports complete-spell residence bounds from observed entry and exit intervals.",
                    },
                    **{
                        k: {"type": "string"}
                        for k in (
                            "topology_ref",
                            "force_field_ref",
                            "method_profile_ref",
                            "sampling_ref",
                        )
                    },
                },
            ) | {
                # Keep the common missing field visible instead of losing it inside anyOf.
                "if": {"required": ["paths"], "not": {"anyOf": [{"required": ["aimd"]}, embedded_dump]}},
                "then": {"required": ["topology"]},
            } | {"anyOf": [
                {"required": ["saved_profiles", "project_root"]},
                {"required":["detail","paths","topology","discard_ps","stride","alignment"],
                 "properties":{"detail":{"const":"alignment"}}},
                {"required":["detail","paths","topology","discard_ps","stride","hbonds","sampling_tick_ps","max_interval_ps"],
                 "properties":{"detail":{"const":"hydrogen"},"stride":{"const":1}}},
                {"required":["detail","paths","discard_ps","stride","hbonds"],
                 "properties":{"detail":{"const":"hydrogen"},"stride":{"const":1}},
                 "anyOf":[{"required":["topology","native"]},{"required":["aimd"]},embedded_dump]},
                {"required":["detail","paths","discard_ps","stride","rdf_sites","rdf_edges_nm"],
                 "properties":{"detail":{"const":"rdf"}}},
                {"required":["detail","paths","discard_ps","stride","block_frames","msd_block_max_lag_frames"],
                 "properties":{"detail":{"const":"msd"}},
                 "oneOf":[
                     {"required":["molecule_blocks"]},
                     {"required":["molecules"],"properties":{"molecules":{"minItems":1}}},
                     {"required":["msd_directional"],"properties":{"msd_directional":{"required":["mobile_atoms"]}}},
                 ]},
                {"required": ["paths","discard_ps","stride","block_frames","surface","carbon","nitrogen","edges_nm"]},
            ]},
            handler=md_analysis_interface,
        ),
        ToolSpec(
            name="md_analysis_profile",
            description="Return available MD analysis libraries and fallback lightweight analyzers.",
            input_schema=object_schema({}),
            handler=md_analysis_profile,
        ),
        ToolSpec(
            name="md_analysis_python_probe",
            description="Probe MD analysis imports. Optionally inspect local MD executables and parameterization libraries in the audited runtime.",
            input_schema=object_schema(
                {
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300},
                    "probe_backends": {"type": "boolean"},
                }
            ),
            handler=md_analysis_python_probe,
        ),
        ToolSpec(
            name="md_analysis_energy_table",
            description="OpenMM 温度、密度与室温平衡轨迹核对: 生产段的实测温度、目标温度与采样时窗, 按记录的轨迹摘要关联水合层几何, 不自动判平衡。Summarize a table column, ordered GROMACS energy XVGs or pass thermo_inputs from a complete unbiased OpenMM run or a checked LAMMPS project to check production segments. For local LAMMPS text logs set lammps_final_step to check engine errors and integer steps in each thermo run. Check collected stdout and stderr separately.",
            input_schema=object_schema(
                {
                    "path": {"type": "string"},
                    "column": {"type": "string"},
                    "delimiter": {"type": "string"},
                    "execute":{"type":"boolean","default":False},
                    "thermo_report":object_schema({
                        "destination":{"type":"string","minLength":1},
                    }, required=["destination"]) | {
                        "description":"OpenMM, LAMMPS or GROMACS project only. With execute=true, write full production CSV per series and one selected trace to a new report directory directly under path. Never edits existing outputs."
                    },
                    "thermo_results":{"type":"array","minItems":1,"maxItems":8,"items":object_schema({
                        "seed":{"type":"integer","minimum":1},
                        "status":{"enum":["ok","unavailable"]},
                        "missing_terms":{"type":"array","items":{"enum":energy_terms}},
                        "reason":{"enum":["unverified_input_gro","unverified_seed_or_production_mdp","unverified_production_tpr","unverified_trajectory","incomplete_seed"]},
                        "thermo_inputs":seed_energy,
                    },required=["seed","status","missing_terms"]),"description":"Copy GROMACS collect thermo_results unchanged, with local project path and column Temperature, Pressure, Density or Volume. Compare native seed traces, reporting exclusions. No pooling."},
                    "thermo_window_origin":{"enum":["absolute","first_retained"],"description":"Only with thermo_window_ps. Default absolute; first_retained measures ps from each run's first archived selected observation, not an equilibration estimate."},
                    "thermo_window_ps":{**edges,"minItems":2,"maxItems":2,"description":"OpenMM progress_thermo_inputs: two saved absolute ps endpoints, read-only temperature. Otherwise use thermo_saved pointing to pinned manifest.json files rather than analysis.json. Recompute each mean and diagnostics over this closed ps interval (absolute by default) using archived CSVs, without reintroducing discarded rows or interpolating. OpenMM may also select another archived comparison column."},
                    "thermo_saved":{"type":"array","minItems":2,"maxItems":6,
                        "items":object_schema({
                            "label":{"type":"string","pattern":"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,11}$"},
                            "path":{"type":"string","minLength":1},"sha256":digest,
                        },required=["label","path","sha256"]),
                        "description":"Compare pinned thermo report analysis.json files under path without raw data. Choose column pressure_bar, temperature_k, volume_nm3 or density_kg_m3. Retain actual windows and within-run SEM; no pooling. GROMACS seed reports retain a point per available seed and exclusions, without an ensemble mean. shared_source_with flags common recorded inputs, not sample overlap. Optional thermo_report saves summary CSV and editable scatter."},
                    "openmm_production": openmm_receipt | {
                        "properties": {
                            **openmm_receipt["properties"],
                            "progress_end_step":{"type":"integer","minimum":1,"description":"Only from progress_thermo_inputs on a verified incomplete OpenMM run. Read-only."},
                            "extension_history": {"type":"array","minItems":1,"maxItems":254,
                                "items":object_schema({"output_dir":{"type":"string","minLength":1},"checkpoint_sha256":digest},
                                    required=["output_dir","checkpoint_sha256"]),
                                "description":"Ordered earlier extension directories and checkpoint pins. Copy thermo_inputs unchanged."},
                            "parent_output_dir": {"type":"string","minLength":1,"description":"For a verified single-seed extension only. The original run directory; path is the new segment directory."},
                        },
                        "description":"Use thermo_inputs unchanged. path is the run directory. Choose column temperature_k, potential_kj_mol, kinetic_kj_mol, pressure_bar, volume_nm3 or density_kg_m3 (requires total_mass_da)."
                    },
                    "gromacs_energy":{"type":"array","minItems":1,"maxItems":32,"items":object_schema({
                        "path":{"type":"string","minLength":1},"expected_sha256":digest,
                        "source_edr_sha256":digest | {"description":"Optional upstream EDR digest from analysis_result.thermo_inputs. Requires expected_sha256 for the local XVG. EDR not read locally."},
                    },required=["path"]),"description":"One trajectory of ordered gmx energy Grace XVGs relative to path (project root). Exact column legend: Temperature, Pressure, Volume, Density, Potential, Kinetic-En., Total-Energy, Conserved-En. or Enthalpy. Use a single physical unit per file. One identical boundary observation allowed."},
                    "lammps_production":lammps_production | {"description":"Use thermo_inputs from project analysis. Checks log.lammps under path, retains dump-covered stages and uses the prepared real/metal clock. Use Temp, Press, a supported energy column or (periodic 3D read_data only) Density or Volume."},
                    "lammps_restarts":lammps_restarts,
                    "production_start_ps":{"type":"number","minimum":0,"description":"OpenMM, LAMMPS or GROMACS project only. Inclusive absolute simulation time, not elapsed production time."},
                    "lammps_final_step": {"type": "integer", "minimum": 0},
                    "lammps_units": {"enum":["real","metal"],"description":"Convert common energy columns to kJ/mol, Press to bar, Time to ps, Temp to K. Assumes declared units and preserves native extensive or per-atom basis."},
                    "continuous_restart":{"type":"boolean","description":"Require equal step and matching selected value at each adjacent thermo boundary."},
                    "topology_ref": {"type": "string"},
                    "force_field_ref": {"type": "string"},
                    "method_profile_ref": {"type": "string"},
                    "sampling_ref": {"type": "string"},
                },
                required=["path", "column"],
            ),
            handler=md_analysis_energy_table,
        ),
        ToolSpec(
            name="md_analysis_rdf_from_distances",
            description="Count pair distances in left-closed, right-open decimal bins below r_max. Raw counts only, no RDF density/shell normalization.",
            input_schema=object_schema(
                {
                    "distances": {"type": "array", "items": {"type": "number"}},
                    "bin_width": {"type": "number"},
                    "r_max": {"type": "number"},
                    "topology_ref": {"type": "string"},
                    "force_field_ref": {"type": "string"},
                    "method_profile_ref": {"type": "string"},
                    "sampling_ref": {"type": "string"},
                },
                required=["distances", "bin_width", "r_max"],
            ),
            handler=md_analysis_rdf_from_distances,
        ),
        ToolSpec(
            name="md_analysis_diffusion_from_msd",
            description="Fit declared lag and MSD arrays, inline Grace XVG, or project xvg_files. Compare file slopes only with matching support and distinct declared replica lineages. Check labels against units and dimensions. Descriptive candidate D only, no diffusion or sampling qualification.",
            input_schema=object_schema(
                {
                    "time": {"type": "array", "items": {"type": "number"}},
                    "msd": {"type": "array", "items": {"type": "number"}},
                    "project_root": {"type":"string","minLength":1},
                    "execute":{"type":"boolean"},
                    "msd_report": object_schema({
                        "destination":{"type":"string","minLength":1},
                        "compact":{"type":"boolean"},
                    }, required=["destination"]) | {
                        "description":"Optional analysis JSON, fit CSV and editable MSD overlay in a new project directory. Requires xvg_files and execute=true. Compact omits per-series arrays from the reply."
                    },
                    "xvg_files": {
                        "type":"array", "minItems":1, "maxItems":16,
                        "description":"Read complete project MSD files. Top-level units are defaults; fit bounds always use top-level time_unit. Compare one physical observable per call. Supply both stable parent trajectory_ref and independent replica_id for conditional SEM.",
                        "items": object_schema({
                            "path":{"type":"string","minLength":1},
                            "expected_sha256":digest,
                            "replica_id":{"type":"string","minLength":1,"maxLength":96,"pattern":r"\S"},
                            "trajectory_ref":{"type":"string","minLength":1,"maxLength":256,"pattern":r"\S"},
                            "gromacs_source":GromacsMsdSource.model_json_schema() | {
                                "description":"Retain from analysis_result.msd_inputs with the matching XVG expected_sha256. Input hashes do not replace parent trajectory_ref."},
                            "time_unit":{"enum":["fs","ps","ns","s"]},
                            "msd_unit":{"enum":["nm^2","angstrom^2","m^2"]},
                            "xvg_series_index":{"type":"integer","minimum":0,"maximum":31},
                        }, required=["path"]),
                    },
                    "xvg_text": {
                        "type": "string", "minLength": 1, "maxLength": 1_000_000,
                        "description": "Complete XY/NXY text including original headers. Numeric rows must already be in the supplied lag and MSD units.",
                    },
                    "xvg_series_index": {
                        "type": "integer", "minimum": 0, "maximum": 31,
                        "description": "Zero-based Grace sN, excluding the lag column. Required for multiple series.",
                    },
                    "dimensions": {"type": "integer", "minimum": 1, "maximum": 3},
                    "time_unit": {"type": "string", "enum": ["fs", "ps", "ns", "s"]},
                    "msd_unit": {"type": "string", "enum": ["nm^2", "angstrom^2", "m^2"]},
                    "fit_start": {"type": "number", "minimum": 0},
                    "fit_end": {"type": "number", "exclusiveMinimum": 0},
                    "finite_size": object_schema({
                        "geometry": {"const": "homogeneous_bulk_cubic_pbc"},
                        "cell_nm": {"type": "array", "minItems": 3, "maxItems": 3,
                                    "items": {**edges, "minItems": 3, "maxItems": 3}},
                        "temperature_k": temperature,
                        "shear_viscosity_mpa_s": {"type": "number", "exclusiveMinimum": 0},
                        "viscosity_source_ref": {"type": "string", "minLength": 1},
                        "cell_source_ref": {"type": "string", "minLength": 1},
                    }, required=["geometry", "cell_nm", "temperature_k", "shear_viscosity_mpa_s",
                                 "viscosity_source_ref", "cell_source_ref"]) | {
                        "description": "Report the separate Yeh-Hummer term for a declared fixed cubic bulk cell with periodic boundaries, independently sourced shear viscosity in mPa s and a 3D MSD fit.",
                    },
                    "topology_ref": {"type": "string"},
                    "force_field_ref": {"type": "string"},
                    "method_profile_ref": {"type": "string"},
                    "sampling_ref": {"type": "string"},
                },
                required=[
                    "dimensions",
                    "time_unit",
                    "msd_unit",
                    "fit_start",
                    "fit_end",
                ],
            ) | {"oneOf": [
                {"required": ["time", "msd"], "not": {"anyOf": [
                    {"required": ["xvg_text"]}, {"required": ["xvg_series_index"]},
                    {"required": ["project_root"]}, {"required": ["xvg_files"]},
                ]}},
                {"required": ["project_root","xvg_files"], "not": {"anyOf": [
                    {"required": ["time"]}, {"required": ["msd"]},
                    {"required": ["xvg_text"]}, {"required": ["finite_size"]},
                ]}},
                {"required": ["xvg_text"], "not": {"anyOf": [
                    {"required": ["project_root"]}, {"required": ["xvg_files"]},
                    {"required": ["time"]}, {"required": ["msd"]},
                ]}},
            ]},
            handler=md_analysis_diffusion_from_msd,
        ),
        ToolSpec(
            name="md_analysis_free_energy",
            description="Estimate A to B free energy in kJ/mol from arrays or fixed-state GROMACS dhdl XVG. Native lambda vectors bind XVG states for TI, BAR and MBAR. Vector TI follows native state order; each changing component needs a unique explicitly named derivative in every XVG. Repeated MBAR states need independent samples.",
            input_schema=object_schema({
                "temperature_k": {"type":"number","exclusiveMinimum":0},
                "method": {"enum":["fep_forward","fep_reverse","bar","ti","mbar"]},
                "forward_delta_u_kj_mol": samples,
                "reverse_delta_u_kj_mol": samples,
                "lambda": samples,
                "dudlambda_kj_mol": samples,
                "ti_windows": {
                    "type": "array", "minItems": 2,
                    "items": object_schema({
                        "lambda": {"type": "number"},
                        "time_ps": samples,
                        "dudlambda_kj_mol": samples,
                        "time_range_ps": {**samples, "minItems": 2, "maxItems": 2},
                        "max_sample_gap_ps": {"type": "number", "exclusiveMinimum": 0},
                    }, required=["lambda", "time_ps", "dudlambda_kj_mol"]),
                },
                "project_root": {"type":"string","minLength":1,"description":"Scope all native XVG windows and continuations to one project, including relative paths."},
                "execute":{"type":"boolean","default":False},
                "dhdl_report":object_schema({
                    "destination":{"type":"string","minLength":1},
                    "compact":{"type":"boolean","default":False},
                },required=["destination"]) | {"description":"Write native GROMACS TI, BAR or MBAR analysis JSON, state and window CSV, PNG and editable plot into a new directory. Requires project_root and execute=true. Compact returns estimates and manifest; the archive keeps full matrices and requested sample indices."},
                "gromacs_dhdl_windows": {
                    "description": "Native fixed-state XVGs require matching temperature and ordered lambda components, kJ/mol energy axis and no conflicting series units.",
                    "type": "array", "minItems": 2, "maxItems": 128,
                    "items": object_schema({
                        "path": {"type": "string", "minLength": 1},
                        "lambda": {"type": "number"},
                        "time_column": {"type": "integer", "minimum": 0},
                        "dudlambda_column": {"type": "integer", "minimum": 0},
                        "time_unit": {"enum": ["ps", "fs"]},
                        "continuations": {
                            "type":"array","minItems":1,"maxItems":127,
                            "items": object_schema({
                                "path":{"type":"string","minLength":1},
                                "time_unit":{"enum":["ps","fs"]},
                                "expected_sha256":{"type":"string","pattern":"^[0-9a-f]{64}$"},
                            },required=["path"]),
                            "description":"Ordered native XVG continuations of this same state and replica. Each needs a full header. Require max_sample_gap_ps. Exact suffix overlaps counted once. Time unit defaults to first file. expected_last_time_ps applies to joined window.",
                        },
                        "state_index": {"type": "integer", "minimum": 0},
                        "replica_id": {"type": "string", "minLength": 1, "maxLength": 96},
                        "expected_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                        "production":production_receipt | {"description":"From collect.dhdl_inputs only. Retain the corresponding production_binding_sha256 and XVG digest. Native window, no continuations."},
                        "production_binding_sha256":digest,
                        **dhdl_selection,
                    }, required=["path"]) | {"oneOf": [
                        {"required": ["lambda"]},
                        {"required": ["state_index"]},
                    ]},
                },
                "gromacs_lambda_states": lambda_grid,
                "gromacs_dhdl_collections": {
                    "type":"array","minItems":2,"maxItems":128,
                    "items":object_schema({
                        "workdir":{"type":"string","minLength":1},
                        "seed":{"type":"integer","minimum":1},
                        **dhdl_selection,
                        "dhdl_inputs":object_schema({
                            "gromacs_lambda_states":lambda_grid,
                            "excluded_seeds":{"type":"array","minItems":1,"maxItems":64,
                                "items":object_schema({
                                    "seed":{"type":"integer","minimum":1},
                                    "reason":{"enum":["incomplete_seed","unverified_input_gro","unverified_seed_or_production_mdp","unverified_production_tpr","unverified_trajectory","unverified_dhdl_file","unverified_dhdl_inputs","unverified_production_files"]},
                                },required=["seed","reason"])},
                            "gromacs_dhdl_windows":{"type":"array","minItems":1,"maxItems":64,
                                "items":object_schema({
                                    "path":{"type":"string","minLength":1},
                                    "state_index":{"type":"integer","minimum":0},
                                    "expected_sha256":digest,
                                    "production_binding_sha256":digest,
                                    "production":production_receipt,
                                }, required=["path","state_index","expected_sha256","production_binding_sha256","production"])},
                        },required=["gromacs_lambda_states","gromacs_dhdl_windows"]),
                    },required=["workdir","dhdl_inputs"]),
                    "description":"Copy workdir and dhdl_inputs per collected state under project_root. Choose seed when multiple are available or excluded_seeds is present. All schedules must match in native order. For each collection set time_range_ps beside workdir, not inside its receipt. Use explicit windows for repeated independent MBAR states.",
                },
                "gromacs_unsampled_target_indices": {
                    "type": "array", "uniqueItems": True, "maxItems": 126,
                    "items": {"type": "integer", "minimum": 0},
                    "description": "MBAR-only states evaluated in every supplied window but never sampled.",
                },
                "gromacs_decorrelate": {
                    "type": "boolean",
                    "description": "Thin native BAR/MBAR windows on a resolvable uniform clock, checked separately for each replica.",
                },
                "blocks": {"type":"integer","minimum":2,"maximum":64},
                "decorrelate_work": {"type": "boolean"},
                "reduced_potentials": {"type":"array","items":{"type":"array","items":{"type":"number"},"minItems":1}},
                "sample_counts": {"type":"array","items":{"type":"integer","minimum":1},"minItems":2},
                "decorrelation_observables": {"type": "array", "items": samples},
                "equilibration_start_indices": {
                    "type": "array", "items": {"type": "integer", "minimum": 0},
                },
                "minimum_sampled_overlap": {
                    "type": "number", "minimum": 0, "exclusiveMaximum": 1,
                    "description": "MBAR sampled windows must be connected by paths of bidirectional overlaps above this cutoff. Unsampled targets cannot bridge gaps.",
                },
                "include_sample_indices": {"type": "boolean"},
                **refs,
            }, required=["temperature_k"]) | {"oneOf": [
                {
                    "properties": {"method": {"enum": ["ti", "bar", "mbar"]}},
                    "required": ["method", "gromacs_dhdl_windows", "gromacs_lambda_states"],
                },
                {
                    "properties": {"method": {"enum": ["ti", "bar", "mbar"]}},
                    "required": ["method", "project_root", "gromacs_dhdl_collections"],
                },
                {"properties":{"method":{"const":"bar"}}, "required":["forward_delta_u_kj_mol","reverse_delta_u_kj_mol"]},
                *[{"properties":{"method":{"const":method}}, "required":["method", *keys]}
                  for method, keys in (
                      ("fep_forward", ["forward_delta_u_kj_mol"]),
                      ("fep_reverse", ["reverse_delta_u_kj_mol"]),
                      ("mbar", ["reduced_potentials","sample_counts"]),
                  )],
                {
                    "properties": {"method": {"const": "ti"}}, "required": ["method"],
                    "oneOf": [
                        {"required": ["lambda", "dudlambda_kj_mol"]},
                        {"required": ["ti_windows"]},
                        {
                            "required": ["gromacs_dhdl_windows"],
                            "not": {"required": ["gromacs_lambda_states"]},
                        },
                    ],
                },
            ]},
            handler=md_analysis_free_energy,
        ),
        ToolSpec(
            name="md_analysis_transport_properties",
            description="Analyze fixed-volume shear stress (bar) or total charge current (e nm/ps). Green-Kubo requires uniform sampling and returns running_estimate in mPa*s or S/m separately from the raw integrated correlation. Einstein-Helfand also accepts explicit physical lags.",
            input_schema=object_schema({
                "method": {"enum":["green_kubo","einstein_helfand"]},
                "property": {"enum":["viscosity","conductivity"]},
                "project_root":{"type":"string","minLength":1},
                "execute":{"type":"boolean"},
                "gk_saved":object_schema({
                    "runs":{"type":"array","minItems":1,"maxItems":16,"items":object_schema({
                        "path":{"type":"string","minLength":1},"sha256":digest,
                        "replica_id":{"type":"string","minLength":1,"maxLength":96,"pattern":r"\S"},
                        "trajectory_ref":{"type":"string","minLength":1,"pattern":r"\S"},
                    },required=["path","sha256","replica_id"])},
                    "ensemble":object_schema({"path":{"type":"string","minLength":1},"sha256":digest},required=["path","sha256"]),
                    "ensembles":{"type":"array","minItems":2,"maxItems":8,
                        "items":object_schema({
                            "label":{"type":"string","pattern":"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,19}$"},
                            "path":{"type":"string","minLength":1},"sha256":digest,
                        },required=["label","path","sha256"]),
                        "description":"Compare labeled ensembles on their native lag grids, 16 curves total, no pooling. Copy each report.gk_saved.ensemble and add a unique label."},
                    "independent_replicas":{"type":"boolean"},
                }) | {"oneOf":[{"required":["runs"]},{"required":["ensemble"]},{"required":["ensembles"]}],
                    "description":"Review complete single-run analysis.json files or labeled ensembles from multi-run shear_xvg, openmm_current, trr_collection or gk_saved reports, up to 32 MiB combined. Use report.gk_saved for a labeled shear run or file_sha256['analysis.json']. Do not rename a recorded trajectory_ref. Stored physical units and conditions only. Set plateau_window_ps to recompute a descriptive mean. Pool only declared independent replicas of one system with distinct parent trajectory_ref."
                },
                "gk_report":object_schema({
                    "destination":{"type":"string","minLength":1},
                },required=["destination"]) | {
                    "description":"Write all evaluated lags from shear_xvg, lammps_shear, lammps_current, openmm_current, trr_collection or trr_current (explicit max_lag <=1024) or gk_stream_states or gk_saved to a new project directory. Requires execute=true. curve_page limits the reply only."
                },
                "lammps_current":object_schema({
                    **dump_segment,
                    "prepared_fixed_charge_sha256":digest | {"description":"Project data binding for sorted IDs, atom types and fixed charges at six significant digits. All frames must retain identical recorded charges."},
                    "particles":{"type":"integer","minimum":2,"maximum":250000},
                    "production_start_ps":{"type":"number","minimum":0},
                    "by_atom_type":{"type":"boolean"},
                    "continuations":{"type":"array","maxItems":31,
                        "items":object_schema(dump_segment,required=list(dump_segment))},
                },required=[*dump_segment,"particles"]) | {
                    "description":"Charge current from fixed-cell LAMMPS dump all custom id type x y z q vx vy vz. Copy trajectory, native and expected_last_step per project segment. Declare full system atom count. Up to 5 million particle records and 250000 unique samples; real dt in fs, metal dt in ps."
                },
                "openmm_current": object_schema({
                    **openmm_receipt["properties"],
                    "production_start_ps":{"type":"number","minimum":0},
                },required=openmm_receipt["required"]) | {
                    "description":"Use transport_inputs from NVT with record_current=true and choose max_lag. Reads verified OpenMM production TSVs, target temperature and per-seed fixed volume. Optional inclusive absolute start in ps on the half-step velocity clock."
                },
                "trr_current":trr_current,
                "trr_collection":object_schema({
                    "replica_results":{"type":"array","minItems":2,"maxItems":16,"items":object_schema({
                        "seed":{"type":"integer","minimum":1},"exit_code":{"const":0},
                        "production_mdp_sha256":digest,"trr_current":trr_current | {
                            "required":[*trr_current["required"],"expected_sha256","step_interval","expected_last_step"]},
                    },required=["seed","exit_code","production_mdp_sha256","trr_current"])},
                    "trajectory_refs":{"type":"object","additionalProperties":{"type":"string","minLength":1,"pattern":r"\S"}},
                    "independent_replicas":{"type":"boolean"},
                },required=["replica_results"]) | {
                    "description":"Pass 2-16 successful collect_current replica_results. Fresh per-seed Green-Kubo curves; no pooling unless independent_replicas and distinct parent trajectory_refs keyed by seed are supplied. Optional paired_helfand."
                },
                "lammps_shear":object_schema({
                    **lammps_receipt, "lammps_restarts":lammps_restarts,
                    "production_start_ps":{"type":"number","minimum":0},
                },required=list(lammps_receipt)) | {
                    "description":"Pass project thermo_inputs and optional ordered lammps_restarts. Requires checked fixed-cell stages, uniform observations of Pxy, Pxz, Pyz and constant Volume. Uses real/metal units and measured volume; supply temperature_k separately."
                },
                "shear_xvg":{
                    "oneOf":[pressure_file, object_schema({
                        "runs":{"type":"array","minItems":1,"maxItems":16,"items":object_schema({
                            "replica_id":{"type":"string","minLength":1,"maxLength":96,"pattern":r"\S"},
                            "trajectory_ref":{"type":"string","minLength":1,"pattern":r"\S"},
                            "segments":{"type":"array","minItems":1,"maxItems":64,"items":pressure_file},
                        },required=["segments"])},
                    },required=["runs"])],
                    "description":"Read a project XVG with explicit time and bar axes and unique Pres-XY, Pres-XZ, Pres-YZ legends. Optional inclusive observed window in ps. For Green-Kubo with max_lag use runs of ordered, adjacent segments (64 files total) with at most one identical boundary observation. Short initial files are allowed; each joined run needs max(16, max_lag + 2) unique samples."
                },
                "time_ps": samples,
                "observable": transport_signal,
                "flux": transport_signal,
                "replicas": {
                    "type": "array", "minItems": 2, "maxItems": 16,
                    "items": object_schema({
                        "id": {"type": "string", "minLength": 1, "maxLength": 96},
                        "time_ps": samples,
                        "observable": transport_signal,
                        "flux": transport_signal,
                        "volume_nm3": {"type": "number", "exclusiveMinimum": 0},
                        "current_contributors": current_contributors,
                    }, required=["id", "time_ps"]) | {
                        "oneOf": [{"required": ["observable"]}, {"required": ["flux"]}],
                    },
                },
                "observable_unit": {"enum":["bar","e_nm_ps"]},
                "flux_unit": {"enum":["bar","e_nm_ps"]},
                "temperature_k": {"type":"number","exclusiveMinimum":0},
                "volume_nm3": {"type":"number","exclusiveMinimum":0},
                "max_lag": {"type":"integer","minimum":1},
                "gk_stream_states": {
                    "type":"array", "minItems":2,"maxItems":16,"items":{"type":"object"},
                    "description":"Review complete Green-Kubo receipts from separate replicas without new rows. Use plateau_window_ps or endpoints. Requires distinct stored trajectory_ref and replica_id for SEM; do not split one parent trajectory.",
                },
                "gk_stream_state": {
                    "type": "object",
                    "description": "Green-Kubo single-trajectory stream. Pass {} initially, then the original receipt with adjacent new rows or one identical boundary row. Preserve all source references, replica identity, sampling interval, units and ensemble settings. For continuation_mismatch check error.expected_fields and restore the previous state or rebuild from the first sample.",
                },
                "trajectory_ref": {"type":"string","minLength":1,"pattern":r"\S","description":"Optional stable source trajectory ID for one Green-Kubo stream, shared across its ordered segments."},
                "replica_id": {"type":"string","minLength":1,"maxLength":96,"pattern":r"\S","description":"Optional immutable ID of the replica feeding this Green-Kubo stream."},
                "max_sample_gap_ps": {"type": "number", "exclusiveMinimum": 0},
                "lags_ps": {**samples, "minItems": 3, "maxItems": 512},
                "curve_page": object_schema({
                    "offset": {"type": "integer", "minimum": 0},
                    "limit": {"type": "integer", "minimum": 0, "maximum": 2048},
                }),
                "blocks": {"type":"integer","minimum":2,"maximum":64},
                "variable_volume": {"type": "boolean"},
                "paired_helfand": {
                    "type":"boolean",
                    "description":"Compare a Green-Kubo plateau mean and a raw-flux Einstein-Helfand slope on the same lag window using one fixed-volume file source. Requires plateau_window_ps. Use max_lag <=1024 with fresh files or gk_saved with complete paired archives. Not independent samples.",
                },
                "plateau_window_ps": {
                    **samples, "minItems": 2, "maxItems": 2,
                },
                "plateau_tolerance": {"type": "number", "exclusiveMinimum": 0},
                "current_contributors": current_contributors,
                "fit_start_ps": {"type":"number","minimum":0},
                "fit_end_ps": {"type":"number","exclusiveMinimum":0},
                **refs,
            }, required=["method","property"]) | {"oneOf": [
                {"properties":{"method":{"const":"green_kubo"}},"required":["project_root","gk_saved"]},
                {"properties":{"property":{"const":"conductivity"},"method":{"const":"green_kubo"}},
                 "required":["temperature_k","project_root","max_lag","trr_collection"]},
                {"properties":{"property":{"const":"conductivity"},"method":{"const":"green_kubo"}},
                 "required":["project_root","max_lag","openmm_current"]},
                {"properties":{"property":{"const":"conductivity"}},
                 "required":["temperature_k","project_root","max_lag"],
                 "oneOf":[{"required":["trr_current"]},{"required":["lammps_current"]}],
                 "anyOf":[{"properties":{"method":{"const":"green_kubo"}}},
                          {"properties":{"method":{"const":"einstein_helfand"}},"required":["fit_start_ps","fit_end_ps"]}]},
                {"properties":{"property":{"const":"viscosity"},"method":{"const":"green_kubo"}},
                 "required":["temperature_k","project_root","lammps_shear","max_lag"]},
                {"properties":{"property":{"const":"viscosity"}}, "required":["temperature_k","project_root","shear_xvg","volume_nm3"],
                 "oneOf":[{"properties":{"method":{"const":"green_kubo"}}},
                          {"properties":{"method":{"const":"einstein_helfand"}},"required":["fit_start_ps","fit_end_ps"]}]},
                {"properties":{"method":{"const":"green_kubo"}}, "required":["temperature_k","observable_unit"],
                 "oneOf": [{"required": ["observable", "time_ps", "volume_nm3"]}, {"required": ["replicas"]}, {"required":["gk_stream_states"]}]},
                {"properties":{"method":{"const":"einstein_helfand"}}, "required":["temperature_k","flux_unit","fit_start_ps","fit_end_ps"],
                 "oneOf": [{"required": ["flux", "time_ps"]}, {"required": ["replicas"]}]},
            ]},
            handler=md_analysis_transport_properties,
        ),
    ]


def _aimd_tool() -> ToolSpec:
    from chem_compute_md.aimd_mcp import REQUEST

    request = REQUEST.json_schema()
    definitions = request.pop("$defs")
    schema = object_schema(
        {
            "project_root": {"type": "string", "minLength": 1, "description": "Existing local project directory."},
            "execute": {"type": "boolean", "default": False, "description": "True for ingest and explicit bundle publication."},
            "request": request,
        },
        required=["project_root", "request"],
    )
    schema["$defs"] = definitions
    return ToolSpec(
        name="md_analysis_aimd",
        description=(
            "Read local VASP, CP2K, closed PWscf or MLMD extxyz segments into a project-local cache. "
            "Operations: ingest, inspect, inspect_engine_run, frame, analyze, bias_evidence, integrate_blue_moon, "
            "ipi_centroid, vibrations, compare_vibrations, displacement, export_window, select, label, bind. "
            "Use execute=true to ingest segments, materialize selection pages or publish a new bundle. "
            "Opt in to open-tail recovery on the final segment or bracketed gap filling on a closed segment. "
            "Sealed suffix replacement replays from the first changed segment in one transaction. "
            "Open ingest reports complete-frame watermarks and can pause on mandatory companion conflicts. "
            "Verified VASP XML and native log prefixes can resume at commit boundaries. "
            "Indexed force and velocity streams can carry explicit units and sparse evidence. "
            "Reads verify source SHA-256. Timing uses fs, geometry Å, energies eV and forces eV/Å. "
            "Stress is tensile-positive eV/Å³ in xx, yy, zz, yz, xz, xy order. "
            "Analyze can report compression-positive tensor statistics and account for frozen atoms. "
            "Declare integrator, ensemble coupling, constraints and COM velocity removal to document kinetic DOF. "
            "Interfacial areal densities use two declared periodic lattice axes. "
            "mlmd_extxyz requires complete unlabeled samples, trajectory_id, timestep_fs and save stride "
            "step_interval; predicted energies are not DFT labels. Select can group VASP sites by "
            "vasp_species_order and export reversible maps for single-point backfill. "
            "Optional physical-lag correlations use observed pairs on irregular time grids. "
            "Align Blue Moon, umbrella and well-tempered metadynamics observations with trajectory evidence. "
            "Well-tempered metadynamics also accepts pinned PLUMED COLVAR rbias on a declared save grid. "
            "Inspect literal CP2K or QE input, mapped artifact digests and a native log excerpt or full streamed digest. "
            "Build i-PI centroids only at steps with every declared bead and a consistent cell. "
            "Analyze supports conditional block-mean uncertainty on a uniform time grid. "
            "Hydrostatic stress traces and declared scalar thermodynamic pressure remain distinguishable in GPa. "
            "Step-indexed velocity companions use declared units and frames return Å/fs. "
            "Vibrations provides block VACF and grouped VDOS from reported or derived velocities. "
            "Use destination and execute=true for complete in-band velocity spectra (not IR) and editable plots. "
            "Compare_vibrations sums in-band fractions on each stored native frequency grid; no trajectory needed. "
            "Optional spectral uncertainty reports per-bin standard errors across complete blocks. "
            "A frequency window preserves normalization over the full sampled band. "
            "Select image-resolved events with optional preceding witnesses and background strata, "
            "exclude observations replayed by pinned prior selections, and export contiguous clips. "
            "Displacement reports contiguous periodic elemental and molecular endpoint motion. "
            "Optional physical-time MSD bins and an explicit moving reference use only admissible intervals. "
            "msd_fit_handoff prepares unprojected elemental MSD inputs for a separate descriptive fit. "
            "Vibration, displacement and event evidence supports independent pages and snapshot pinning. "
            "Cache a representative selection once and read ordinal geometry pages against its evidence pin. "
            "Export a verified uniform window with a path-to-hash map for the MD interface and campaign bridges. "
            "MLP handoff uses a declared mother trajectory and may pin the previous iteration manifest. "
            "Bind can check tensor stress and carry forward previously accepted labels. "
            "Bind can withdraw an accepted label in a new lineage manifest. "
            "Select can prepare static geometries and rank retries by supplied force disagreement. "
            "A feedback retry-only selection can seek directly to the requested steps. "
            "Selection feedback pins the previous selection and its training manifest to propose the next batch. "
            "Steps are global after restart offsets, and atom maps are zero based."
        ),
        input_schema=schema,
        handler=md_analysis_aimd,
        annotations={"readOnlyHint": False, "destructiveHint": False, "openWorldHint": False},
    )


def _project_paths(project_root: str) -> ProjectPaths:
    from chem_compute_core.project_engine import project_source
    from chem_compute_md.aimd_mcp import ProjectPaths

    from servers.authorization import (
        AuthorizationTicketRootPolicyError,
        assert_no_reparse_path,
        resolve_project_root,
    )

    try:
        root = resolve_project_root(project_root)
        lexical_root = Path(project_root)
        assert_no_reparse_path(root, lexical_root)
    except (AuthorizationTicketRootPolicyError, OSError, ValueError) as exc:
        raise ValueError(str(exc)) from exc

    def scoped(path: Path) -> Path:
        if any(ord(char) < 32 or ord(char) == 127 for char in str(path)):
            raise ValueError("project_path_contains_control_character")
        candidate = project_source({"project_root": root}, str(path))
        try:
            assert_no_reparse_path(root, candidate)
        except AuthorizationTicketRootPolicyError as exc:
            raise ValueError(str(exc)) from exc
        resolved = candidate.resolve()
        if resolved == root:
            raise ValueError("aimd_path_must_be_a_project_child")
        return resolved

    return ProjectPaths(root, scoped)


def md_analysis_aimd(arguments: JsonDict) -> JsonDict:
    from chem_compute_md.aimd_mcp import aimd_request

    try:
        paths = _project_paths(arguments["project_root"])
    except ValueError as exc:
        return {"status": "blocked", "blockers": ["aimd_project_scope_invalid"], "message": str(exc)}
    return aimd_request(arguments, paths)


def _scope_bias_inputs(options: JsonDict, paths: ProjectPaths) -> None:
    def scoped(row: JsonDict) -> JsonDict:
        result = {**row, "path": str(paths.file(row["path"]))}
        if "continuations" in row:
            result["continuations"] = [str(paths.file(path)) for path in row["continuations"]]
        return result

    if "surface" in options:
        surface = options["surface"].copy()
        for key in ("windows", "reweight"):
            if key not in surface:
                continue
            rows = surface[key] if key == "windows" else [surface[key]]
            bound = [
                {**row, "colvar": scoped(row["colvar"])} if "colvar" in row else row
                for row in rows
            ]
            surface[key] = bound if key == "windows" else bound[0]
        options["surface"] = surface
    if "topology" in options:
        options["topology"] = str(paths.file(options["topology"]))
    if "colvar" in options:
        options["colvar"] = scoped(options["colvar"])
    for name in ("colvar_windows", "trajectory_windows"):
        if name in options:
            options[name] = [scoped(row) for row in options[name]]


def md_analysis_bias(arguments: JsonDict) -> JsonDict:
    readiness = md_analysis_readiness_gate(arguments)
    if readiness["blockers"]:
        return md_analysis_blocked_payload(readiness)
    options = {k: v for k, v in arguments.items() if not k.endswith("_ref")}
    report = options.pop("report", None)
    execute = options.pop("execute", False)
    project_root = options.pop("project_root", None)
    if report is not None:
        if execute is not True or not project_root:
            raise ValueError("PMF report requires project_root and execute=true")
        if options.get("overlap_only"):
            raise ValueError("PMF report requires a solved one-dimensional profile")
        paths = _project_paths(project_root)
        try:
            destination = paths.destination(report["destination"])
        except FileExistsError as exc:
            raise ValueError("PMF destination_already_exists") from exc
        _scope_bias_inputs(options, paths)
    elif execute or project_root is not None:
        raise ValueError("project_root and execution are only for PMF report export")
    encoding = options.pop("colvar_state_encoding", "json")
    state = options.get("colvar_segment_state")
    if encoding != "json" or (state and "encoding" in state):
        from chem_compute_md.trajectory_state import ENCODING, pack_state, unpack_state

        if state is None or encoding not in ("json", ENCODING):
            raise ValueError("compact COLVAR transport requires colvar_segment_state")
        if "encoding" in state:
            options["colvar_segment_state"] = unpack_state(state)
    if "surface" in options:
        from chem_compute_md.bias_surface import surface_profile

        if options.keys() - {"surface", "temperature_k", "time_range_ps", "blocks", "colvar_segment_state"}:
            raise ValueError("surface cannot be combined with one-dimensional bias options")
        result = surface_profile(**options)
    else:
        from chem_compute_md.bias import profile

        result = profile(**options)
    if encoding != "json" and "colvar_segment_state" in result:
        result["colvar_segment_state"] = pack_state(result["colvar_segment_state"])
    if report is not None and destination is not None:
        from chem_compute_md.bias_report import write_profile_report

        result = write_profile_report(destination, options, result, readiness, report.get("compact", False))
    return md_boundary_payload({"status": "ok", "readiness": readiness, **result})


def _resume_state_changed(prior, updated):
    digest = updated.get("state_sha256")
    if digest is not None and isinstance(prior, dict):
        return digest != prior.get("state_sha256")
    return updated != prior


def md_analysis_interface(arguments: JsonDict) -> JsonDict:
    readiness = md_analysis_readiness_gate(arguments)
    if readiness["blockers"]:
        return md_analysis_blocked_payload(readiness)
    from chem_compute_md.interface import RDFRadiusError, analyze_segments
    from chem_compute_md.online import IncompleteMSDBlockError, TrajectoryContinuityError

    # Resumable moments must not acquire different source declarations.
    options = {
        k: v for k, v in arguments.items()
        if arguments.get("detail") in ("density","msd","rdf","hydrogen","alignment") or not k.endswith("_ref")
    }
    motion = options.pop("msd_comparison", None)
    if options.get("detail")=="msd" and not motion:
        motion = {"basis":"nonaffine","component":"total"}
    response=options.pop("response_detail","auto")
    saved = options.pop("saved_profiles", None)
    report = options.pop("profile_report", None)
    progress = options.pop("profile_rdf_progress_nm", None)
    if progress is not None and not saved:
        raise ValueError("profile_rdf_progress_nm requires saved_profiles with pinned manifests")
    checkpoint = options.pop("resume_file", None)
    save_state = (report or {}).get("save_resume_state", False)
    if (checkpoint or save_state) and (
        saved or options.get("detail") not in {"density", "rdf", "msd", "hydrogen", "alignment"}
        or {"native", "aimd", "resume_encoding", "resume_response"}.intersection(options)
        or (checkpoint and "resume_state" in options)
    ):
        raise ValueError("resume_file requires streaming XTC/TRR without competing state transport")
    project = options.pop("project_root", None)
    execute = options.pop("execute", False)
    comparison: JsonDict = {
        k: options.pop(k) for k in ("profile_weighting", "profile_edges_nm", "profile_layer_cn_nm", "profile_residence_marker", "single_run_sem", "profile_hydrogen_triple", "profile_hydrogen_pair", "profile_alignment")
        if k in options
    }
    if options.get("detail") == "alignment" and motion:
        raise ValueError("alignment detail returns rigid fits, not MSD profiles")
    if options.get("detail") == "hydrogen" and motion:
        raise ValueError("hydrogen detail returns residence results, not density or MSD profiles")
    if options.get("detail") == "rdf" and motion:
        raise ValueError("bulk RDF does not use MSD options")
    if bool(report) != execute:
        raise ValueError("profile_report requires execute=true; no other writes supported")
    processed = options.get("charge_profile", {}).get("processed_top")
    verify_charges = None
    if (checkpoint or processed) and not report and comparison:
        raise ValueError("profile options require saved_profiles or profile_report")
    if report or saved or checkpoint or processed or (project and options.get("gromacs_binding")):
        from chem_compute_md.interface_report import compare_profiles, read_saved_result

        if not project:
            raise ValueError("interface report requires project_root")
        paths = _project_paths(project)
        try:
            destination = paths.destination(report["destination"] if report else None)
        except FileExistsError as exc:
            raise ValueError("interface destination_already_exists") from exc
        comparison["msd_comparison"] = motion
        comparison["export_snapshots"] = (report or {}).get("export_snapshots", False)
        molecule_ids = (report or {}).get("snapshot_molecule_ids")
        if (report or {}).get("snapshot_molecule_role") and molecule_ids is None:
            raise ValueError("snapshot_molecule_role requires snapshot_molecule_ids")
        if molecule_ids is not None and (
            not comparison["export_snapshots"] or saved or not options.get("extract_turnover")
            or not (options.get("molecules") or options.get("molecule_blocks"))
        ):
            raise ValueError("snapshot_molecule_ids requires fresh molecular extract_turnover and export_snapshots")
        comparison["static_geometry_format"] = (report or {}).get("static_geometry_format")
        comparison["vasp_species_order"] = (report or {}).get("vasp_species_order")
        if (report or {}).get("snapshot_elements") and (
            not comparison["export_snapshots"] or saved or "aimd" in options or options.get("native",{}).get("order_from_dump")
        ):
            raise ValueError("snapshot_elements requires fresh classical export_snapshots with external topology")
        if saved:
            if "residence_horizon_ps" in options:
                comparison["residence_horizon_ps"] = options.pop("residence_horizon_ps")
            if any(not key.endswith("_ref") for key in options) or "label" in (report or {}):
                raise ValueError("saved_profiles cannot be combined with trajectory options or a report label")
            profiles: Iterable[JsonDict]
            if progress is not None:
                from chem_compute_md.rdf_progress import recover

                profiles, comparison["rdf_progress"] = recover(
                    saved, paths.file, progress, comparison.get("profile_weighting", "frame")
                )
            else:
                profiles = (read_saved_result(item, paths.file) for item in saved)
            summary = compare_profiles(profiles, saved, destination, **comparison)
            from chem_compute_md.trajectory_sites import describe_comparison

            for row in summary["conditions"]:
                if response == "compact" and report and "rdf_progress" in row:
                    for run in row["rdf_progress"]["runs"]:
                        run["segments_in_report"] = len(run.pop("points"))
                describe_comparison(
                    row.get("msd_comparison", {}), row["selection"].get("msd_directional", {}), response
                )
            return md_boundary_payload(dict(
                status="ok", readiness=readiness, profile_report=summary,
                scientific_qualification_passed=False,
            ))
        if report and not report.get("label", "").strip():
            raise ValueError("a fresh profile_report requires a label")
        if checkpoint:
            from chem_compute_md.trajectory_state import load_checkpoint

            options["resume_state"] = load_checkpoint(paths.file(checkpoint["path"]), checkpoint["sha256"])
        for group in [options, *options.get("replicas", [])]:
            group["paths"] = [str(paths.file(p)) for p in group["paths"]]
        if "topology" in options:
            options["topology"] = str(paths.file(options["topology"]))
        if processed:
            from chem_compute_md.charge_profile import processed_topology

            verify_charges = processed_topology(options, paths.file(processed["path"]))
    elif project or comparison:
        raise ValueError("profile options require saved_profiles or profile_report")
    if "aimd" in options:
        options.setdefault("topology", options["paths"][0])
    if options.get("native",{}).get("order_from_dump"):
        options.setdefault("topology",None)
        if report and comparison["export_snapshots"]:
            comparison["snapshot_topology_data"] = {
                "dump_paths": [g["paths"][0] for g in [options, *options.get("replicas", [])]]
            }
    encoding = options.pop("resume_encoding", "json")
    resume_response = options.pop("resume_response", "full")
    state = options.get("resume_state") or {}
    if ("native" in options or "aimd" in options) and (
        options.get("detail") == "density" or state
        or (options.get("detail") in ("rdf","hydrogen","msd") and (encoding != "json" or resume_response != "full"))
    ):
        return md_boundary_payload({
            "status": "blocked",
            "readiness": readiness,
            "blockers": ["md_native_full_analysis_required"],
            "diagnostic": (
                "Use detail=full, rdf, msd or hydrogen without resume options for native or AIMD trajectories. "
                "For smaller replies use response_detail=compact."
            ),
            "scientific_qualification_passed": False,
        })
    if resume_response == "delta" and options.get("detail") not in ("density","msd","rdf","hydrogen","alignment"):
        raise ValueError("resume_response=delta requires a streaming trajectory detail")
    if encoding != "json" or "encoding" in state:
        from chem_compute_md.trajectory_state import ENCODING, pack_state, unpack_state

        if options.get("detail") not in ("density","msd","rdf","hydrogen","alignment") or encoding not in ("json", ENCODING):
            raise ValueError("packed resume_state requires a streaming trajectory detail")
        if "encoding" in state:
            options["resume_state"] = unpack_state(state)
    snapshot_identity = None
    if report and comparison["export_snapshots"] and "aimd" not in options and options["topology"] is not None:
        from chem_compute_md.interface_report import snapshot_topology
        from chem_compute_md.trajectory_stream import _identity

        snapshot_identity = _identity(options["topology"])
        data = snapshot_topology(options["topology"], snapshot_identity, report.get("snapshot_elements"))
        if molecule_ids is not None:
            data["molecule_export"] = dict(
                particle_ids=molecule_ids, sources=options["extract_turnover"],
                role=report.get("snapshot_molecule_role"),
                molecules=options.get("molecules"), blocks=options.get("molecule_blocks"),
            )
        comparison["snapshot_topology_data"] = data
        if (
            options.get("detail") in ("rdf", "msd") and "native" not in options and data["elements"]
            and options.setdefault("topology_symbols", data["elements"]) != data["elements"]
        ):
            raise ValueError("topology_symbols conflict with snapshot_elements")
    try:
        result = analyze_segments(**options)
    except RDFRadiusError as error:
        return md_boundary_payload({
            "status": "blocked",
            "blockers": ["md_rdf_radius_exceeds_cell"],
            "reason": str(error),
            "requested_radius_nm": error.requested_nm,
            "checked_batch_max_radius_nm": error.limit_nm,
            "next_action": (
                "Check rdf_edges_nm units. Use increasing edges from 0. The outer edge must be "
                "at most half the minimum cell height across all selected frames. Later batches "
                "may have a smaller limit. Keep any coordination cutoff on a positive edge; "
                "no automatic clipping."
            ),
            "retry_permitted": False,
            "scientific_qualification_passed": False,
        })
    except IncompleteMSDBlockError as error:
        return md_boundary_payload({
            "status": "blocked",
            "blockers": ["md_msd_incomplete_block"],
            "reason": str(error),
            "sampling": error.sampling,
            "next_action": (
                "Check production trajectory, clock, discard_ps and stride. Supply enough "
                "contiguous retained dynamics frames for the requested block. A snapshot or "
                "minimization is not dynamics; one complete block alone does not establish diffusion."
            ),
            "retry_permitted": False,
            "scientific_qualification_passed": False,
        })
    except TrajectoryContinuityError as error:
        if not options.get("shell") and "extract_times_ps" not in options and not (
            (options.get("detail") == "msd" and error.code == "md_trajectory_overlap_conflict")
            or (options.get("detail") == "rdf" and error.code == "md_trajectory_binding_mismatch")
            or error.code in {"md_last_exit_mismatch", "md_turnover_source_mismatch"}
        ):
            raise
        ranges = {}
        action = error.next_action
        if (
            error.code in {"md_trajectory_step_discontinuity", "md_trajectory_clock_mismatch"}
            and options.get("detail") == "msd"
            and not report and not checkpoint
        ):
            from chem_compute_md.trajectory_stream import shell_segment_ranges

            # Diagnostic replay must not hide the original clock failure.
            with suppress(OSError, EOFError, ValueError, RuntimeError):
                ranges = shell_segment_ranges(options)
            if ranges:
                action += (
                    " See segment_ranges: use paths[source_segment] alone with shell_scan_overrides "
                    "if present. Do not bridge the gap or remove bindings."
                )
        return md_boundary_payload({
            **ranges,
            "status": "blocked",
            "blockers": [error.code],
            "reason": str(error),
            "next_action": action,
            "retry_permitted": False,
            "scientific_qualification_passed": False,
        })
    if verify_charges:
        verify_charges()
    if motion and not report and result.get("status", "ok") == "ok":
        from chem_compute_md.msd_comparison import compare_msd

        result["msd_comparison"] = compare_msd(result.get("replicas", [result]), **motion)
    if report and result.get("status", "ok") == "ok":
        if snapshot_identity is not None and snapshot_identity != _identity(options["topology"]):
            raise ValueError("snapshot topology changed during analysis")
        selection = {k:options[k] for k in (
            "surface", "carbon", "nitrogen", "discard_ps", "stride", "block_frames",
            "paths", "topology", "aimd", "native", "step_clock", "seed", "openmm_binding", "gromacs_binding",
            "replicas", "sampling_tick_ps", "max_interval_ps",
            "msd_directional", "msd_block_max_lag_frames", "transport_fit_ps","residence_lag_frames","max_lag_frames",
            "rdf_sites","rdf_edges_nm","layer_rdf_edges_nm","layer_geometry","hbonds","orientation","molecule_blocks_sha256",
        ) if k in options}
        if options.get("rdf_sites", {}).get("neighbor_exchange") and (
            options.get("gromacs_binding") or options.get("openmm_binding")
        ):
            selection.update({k: options[k] for k in ("step_interval", "expected_last_step") if k in options})
            if "sampling_tick_ps" not in selection:
                primary = result["replicas"][0] if "replicas" in result else result
                tick = primary["sampling_tick_ps"]
                selection.update(sampling_tick_ps=tick, max_interval_ps=tick)
        if options.get("detail") == "hydrogen" and "residence_horizon_ps" in options and "profile_hydrogen_pair" not in comparison:
            comparison["residence_horizon_ps"] = options["residence_horizon_ps"]
        result["profile_report"] = compare_profiles(
            [result], [{"label":report["label"]}], destination, selection=selection,
            save_resume_state=save_state, **comparison
        )
    if result.get("detail") == "msd" and motion:
        for item in [result, *result.get("profile_report", {}).get("conditions", [])]:
            comparison_result = item.get("msd_comparison", {})
            if comparison_result.get("status") == "shared_replica_samples":
                result["weighting"] = comparison_result["weighting"]
                result["limitations"] = (
                    "Shared MSD samples: compare individual curves only; no independent replica SEM or pooled fit."
                )
    if checkpoint or save_state:
        updated = result.pop("resume_state", None)
        if "resume_file" in result.get("profile_report", {}):
            result["checkpoint_status"] = "saved"
        elif checkpoint and updated == options["resume_state"]:
            result["checkpoint_status"] = "unchanged"
        else:
            result["checkpoint_status"] = "not_saved"
    if resume_response == "delta" and "resume_state" in result:
        prior = options.get("resume_state") or {}
        updated = result.pop("resume_state")
        if options.get("replicas") and prior:
            rebuilt = {
                str(run["seed"]) for run in result["replicas"] if run.get("rebuilt_corrupt_state")
            }
            upsert = {
                key: value for key, value in updated.items()
                if key in rebuilt or _resume_state_changed(prior.get(key), value)
            }
            result["resume_state_delta"] = {
                "upsert": upsert if encoding == "json" or not upsert else pack_state(upsert),
                "removed_seeds": sorted(prior.keys() - updated.keys()),
            }
        elif not result.get("rebuilt_corrupt_state") and not _resume_state_changed(prior, updated):
            result["resume_state_reused"] = True
        else:
            result["resume_state"] = updated
    if encoding != "json" and "resume_state" in result:
        result["resume_state"] = pack_state(result["resume_state"])
    from chem_compute_md.trajectory_sites import describe_comparison, describe_groups

    group_spec = options.get("msd_directional", {})
    if group_spec:
        describe_comparison(result.get("msd_comparison", {}), group_spec, response)
        for row in result.get("profile_report", {}).get("conditions", []):
            describe_comparison(row.get("msd_comparison", {}), group_spec, response)
        for run in result.get("replicas", [result]):
            describe_groups(run.get("block_msd", {}), group_spec, response)
    replica_extract = {row["seed"]: row["extract"] for row in options.get("replicas", []) if "extract" in row}
    for run in result.get("replicas",[result]):
        run.pop("hydrogen_entry_follow_up",None)
        if options.get("detail") == "rdf" and "rdf" in run:
            describe_groups(run["rdf"], options["rdf_sites"], response)
        if response == "compact" and (report or {}).get("export_snapshots") and "profile_report" in result:
            frames = run.pop("indexed_snapshots", None) or run.pop("snapshots", [])
            run["snapshots_in_report"] = len(frames)
            run.pop("snapshot_elements", None)
        if "time_ps" not in run or response=="full" or (
            response=="auto" and (run["frames"]<=1024 or run.get("snapshots"))
        ):
            continue
        run["response_detail"]="compact"
        run["time_range_ps"]=[run["time_ps"][0],run["time_ps"][-1]]
        for key in ("time_ps","area_nm2","normals","height_nm","bin_volumes_nm3","lag_ps",
                    "mobile_msd_nm2","lab_msd_nm2","nonaffine_msd_nm2"):
            run.pop(key,None)
        for label in (() if run.get("detail") == "alignment" else ("C","N")):
            for key in ("continuous_survival","block_means_mol_L"):
                run[label].pop(key,None)
        for molecule in run.get("molecules",[]):
            for key in ("com_nm","lab_msd_nm2","nonaffine_msd_nm2"):
                molecule.pop(key,None)
        for species in run.get("species",[]):
            for key in ("continuous_survival","block_means_mol_L"):
                species["profile"].pop(key,None)
        if (
            (comparison.get("profile_alignment") or run.get("detail") == "alignment")
            and "profile_report" in result and "aligned" in run
        ):
            run["aligned"]["atoms_in_report"] = len(run["aligned"].pop("indices"))
            run["aligned"].pop("rmsf_nm")
        for section,keys in (("aligned",["rmsd_nm"]),("shell",["coordination","joint_counts"]),
                             ("hydrogen_network",["edges_per_frame","largest_component"])):
            for key in keys:
                run.get(section,{}).pop(key,None)
        for label in ("C", "N"):
            for layer in run.get("transport", {}).get(label, []):
                for field in (
                    "initially_occupied_origins",
                    "reentered_origins",
                    "retained_origin_fraction",
                    "initial_cohort_lateral_msd_nm2",
                ):
                    layer.pop(field, None)
        run.get("joint_blocks", {}).get("elapsed", {}).pop("blocks", None)
        if not replica_extract.get(run.get("seed"), options.get("extract")):
            run.pop("snapshots",None)
    return md_boundary_payload({"status": "ok", "readiness": readiness, **result})


def md_analysis_profile(_arguments: JsonDict) -> JsonDict:
    return md_boundary_payload(
        {
            "status": "ok",
            "python": MAIN_PYTHON,
            "libraries": {
                "numpy": "main-python",
                "pandas": "main-python",
                "MDAnalysis": "optional probe",
                "MDTraj": "optional probe",
            },
            "fallback_tools": [
                "energy table summary",
                "distance histogram",
                "MSD slope diffusion estimate",
            ],
        }
    )


def md_analysis_python_probe(arguments: JsonDict) -> JsonDict:
    code = """
import contextlib, importlib, importlib.metadata, json, shutil, sys

def probe(name, distribution=None):
    try:
        with contextlib.redirect_stdout(sys.stderr):
            module = importlib.import_module(name)
        try:
            version = importlib.metadata.version(distribution or name)
        except importlib.metadata.PackageNotFoundError:
            version = getattr(module, "__version__", "unknown")
        return {"available": True, "version": version}
    except Exception as exc:
        return {"available": False, "error": type(exc).__name__ + ": " + str(exc)[:512]}

mods = {}
for name in ["numpy", "pandas", "MDAnalysis", "mdtraj"]:
    mods[name] = probe(name)

engines = {}
if "--backends" in sys.argv:
    for name, distribution in {
        "pymbar": "pymbar", "alchemlyb": "alchemlyb", "openff.toolkit": "openff-toolkit",
        "parmed": "ParmEd", "openmm": "openmm",
    }.items():
        mods[name] = probe(name, distribution)
    for name, candidates in {
        "gromacs": ["gmx", "gmx_mpi"], "lammps": ["lmp", "lmp_mpi", "lammps"],
        "plumed": ["plumed"], "ambertools": ["antechamber", "tleap", "parmchk2"],
        "packmol": ["packmol"],
    }.items():
        paths = {candidate: shutil.which(candidate) for candidate in candidates}
        if name == "packmol" and paths["packmol"] is None:
            from pathlib import Path
            import os
            try:
                binary = Path(importlib.metadata.distribution("packmol").locate_file(
                    "packmol/binaries/packmol"
                ))
                if binary.is_file() and os.access(binary, os.X_OK):
                    paths["packmol"] = str(binary)
            except importlib.metadata.PackageNotFoundError:
                pass
        engines[name] = {
            "status": "found" if all(paths.values()) or (name != "ambertools" and any(paths.values()))
                      else ("partial" if any(paths.values()) else "not_found"),
            "paths": paths, "executed": False,
        }
print(json.dumps({"libraries": mods, "executables": engines} if engines else mods,
                 ensure_ascii=False))
"""
    extended = arguments.get("probe_backends", False)
    result = run_process(
        command=[MAIN_PYTHON, "-c", code, *(["--backends"] if extended else [])],
        workdir=tempfile.gettempdir(),
        timeout_seconds=int(arguments.get("timeout_seconds") or 60),
        tool_id="md-analysis-python-probe",
        env_id="main-python",
        side_effect_level="P1_local_process",
        qualification_boundary="MD library import and optional executable discovery",
    )
    if result["status"] == "completed":
        report = json.loads(result["stdout"])
        if extended:
            result["libraries"] = report["libraries"]
            result["executables"] = report["executables"]
        else:
            result["libraries"] = report
    return md_boundary_payload(result, evidence_ceiling="developer_tool_md_import_probe_only")


def _lammps_logs(arguments: JsonDict, project: ProjectPaths | None = None) -> list[tuple[Path, JsonDict]]:
    logs = []
    for source in [arguments,*arguments.get("lammps_restarts", [])]:
        if source["column"] != arguments["column"]:
            raise ValueError("use the same column for every LAMMPS log")
        if project is None:
            log = _project_paths(source["path"]).file("log.lammps")
        else:
            log = project.file(Path(source["path"]) / "log.lammps")
        logs.append((log,source["lammps_production"]))
    return logs


def md_analysis_energy_table(arguments: JsonDict) -> JsonDict:
    readiness = md_analysis_readiness_gate(arguments)
    if readiness["status"] != "PASS":
        return md_analysis_blocked_payload(readiness)
    path = Path(str(arguments["path"])).resolve()
    column = str(arguments["column"])
    report = arguments.get("thermo_report")
    engines = {"openmm_production", "lammps_production", "gromacs_energy", "thermo_saved", "thermo_results"}.intersection(arguments)
    if len(engines) > 1:
        raise ValueError("choose one thermo engine")
    if "thermo_window_origin" in arguments and "thermo_window_ps" not in arguments:
        raise ValueError("thermo_window_origin requires thermo_window_ps")
    progress = "progress_end_step" in arguments.get("openmm_production", {})
    if "thermo_window_ps" in arguments and "thermo_saved" not in arguments and not progress:
        raise ValueError("thermo_window_ps requires saved thermo manifests")
    production = bool(engines)
    if bool(report) != arguments.get("execute", False) or (report and not production):
        raise ValueError("thermo_report requires project thermo_inputs and execute=true")
    if "lammps_restarts" in arguments and "lammps_production" not in arguments:
        raise ValueError("lammps_restarts requires a primary lammps_production input")
    if production:
        if set(arguments) & {"lammps_final_step", "continuous_restart", "lammps_units", "delimiter"}:
            raise ValueError("project thermo_inputs cannot be mixed with other table options")
        paths = _project_paths(arguments["path"])
        try:
            destination = paths.destination(report["destination"]) if report else None
        except FileExistsError as exc:
            raise ValueError("thermo destination_already_exists") from exc
        if destination and (destination.parent != paths.root or destination.name.startswith("seed-")):
            raise ValueError("thermo_report requires a new non-seed directory under the run root")
        if "thermo_saved" in arguments:
            from chem_compute_md.thermo_saved import compare

            if "production_start_ps" in arguments:
                raise ValueError("thermo_saved retains archived windows; cannot recut without raw observations")
            result = compare(
                paths.file, arguments["thermo_saved"], column, destination,
                window=arguments.get("thermo_window_ps"),
                window_origin=arguments.get("thermo_window_origin", "absolute"),
            )
        elif "thermo_results" in arguments:
            from chem_compute_md.gromacs_thermo import compare_seeds

            result = compare_seeds(
                paths.file, arguments["thermo_results"], column, arguments.get("production_start_ps", 0), destination,
            )
        elif "gromacs_energy" in arguments:
            from chem_compute_md.gromacs_thermo import summarize as summarize_gromacs

            result = summarize_gromacs(
                paths.file, arguments["gromacs_energy"], column, arguments.get("production_start_ps", 0), destination
            )
        elif "lammps_production" in arguments:
            from chem_compute_md.lammps_thermo import summarize as summarize_lammps

            logs = _lammps_logs(arguments)
            result = summarize_lammps(logs, column, arguments.get("production_start_ps", 0), destination)
        else:
            from chem_compute_md.openmm_thermo import OpenMMReceiptError, summarize

            receipt = arguments["openmm_production"]
            parent = None
            if "parent_output_dir" in receipt:
                parent = _project_paths(receipt["parent_output_dir"])
            try:
                if progress and (arguments.get("thermo_window_origin", "absolute") != "absolute"
                                 or "production_start_ps" in arguments):
                    raise OpenMMReceiptError(
                        "progress_scope", "Interim temperature requires absolute simulation times.",
                        "Pass progress_thermo_inputs and only thermo_window_ps to select a window.",
                    )
                history = [_project_paths(link["output_dir"]) for link in receipt.get("extension_history", [])]
                roots = [paths.root, *(h.root for h in history)]
                if parent:
                    roots.append(parent.root)
                if any(
                    a.is_relative_to(b) or b.is_relative_to(a)
                    for i, a in enumerate(roots) for b in roots[:i]
                ):
                    raise OpenMMReceiptError(
                        "extension_directory_overlap",
                        "OpenMM extension requires separate parent and branch directories.",
                        "Set path to the extension output and parent_output_dir to the original run. "
                        "Neither directory may contain the other.",
                    )
                result = summarize(
                    paths.file, receipt, column, arguments.get("production_start_ps", 0),
                    destination=destination, parent_file=parent.file if parent else None,
                    history_files=tuple(h.file for h in history), window=arguments.get("thermo_window_ps"),
                )
            except OpenMMReceiptError as error:
                return md_boundary_payload({
                    "status": "blocked",
                    "blockers": [error.code],
                    "reason": str(error),
                    "next_action": error.next_action,
                    "retry_permitted": False,
                    "scientific_qualification_passed": False,
                })
        return md_boundary_payload(dict(result, readiness=readiness, path=str(path)))
    if path.is_dir():
        return md_boundary_payload({
            "status": "blocked", "blockers": ["md_thermo_directory_requires_receipt"],
            "reason": "A directory alone is not an energy table or a verified temperature series.",
            "next_action": "Pass the run's complete thermo_inputs unchanged or select a table "
            "file. For an OpenMM extension recover thermo_inputs with md_engine_openmm_run.",
            "retry_permitted": False, "scientific_qualification_passed": False,
        })
    if "production_start_ps" in arguments:
        raise ValueError("production_start_ps requires project thermo_inputs")
    if "lammps_final_step" in arguments:
        from chem_compute_md.thermo_log import thermo_runs

        runs = thermo_runs(path, column, arguments["lammps_final_step"],arguments.get("lammps_units"),arguments.get("continuous_restart",False))
        return md_boundary_payload({
            "status": "ok", "readiness": readiness, "column": column,
            "runs": runs, "declared_units":arguments.get("lammps_units"), "units_validated": False, "scientific_qualification_passed": False,
        })
    if path.suffix.lower() == ".xvg":
        from chem_compute_core.contracts import ArtifactBundle, ArtifactReceipt
        from chem_compute_md.local_output import parse_md_artifacts

        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        artifact = ArtifactReceipt(
            artifact_id="xvg.energy", uri=str(path), sha256=digest,
            byte_size=path.stat().st_size, media_type="text/plain", role="analysis",
        )
        parsed = parse_md_artifacts(
            ArtifactBundle(run_id="run.xvg", artifacts=[artifact]),
            include_sampling_diagnostics=True, energy_column=column,
        ).data["files"][0]
        return md_boundary_payload({
            **parsed["energy_table"], "status": "ok", "path": str(path), "column": column,
            "row_count": parsed["row_count"], "readiness": readiness, "units_validated": False,
            "sampling_diagnostics": parsed["sampling_diagnostics"],
            "warnings": ["Descriptive statistics only; units and sampling are unverified."],
        })
    delimiter = arguments.get("delimiter")
    rows = read_rows(path, str(delimiter) if delimiter else None, required_column=column)
    values = []
    for row in rows:
        if not row[column].strip():
            raise ValueError("energy_table_value_missing")
        values.append(float(row[column]))
    if any(not math.isfinite(value) for value in values):
        raise ValueError("energy table values must be finite")
    return md_boundary_payload(
        {
            "status": "ok",
            "path": str(path),
            "column": column,
            "row_count": len(rows),
            "value_count": len(values),
            "min": min(values) if values else None,
            "max": max(values) if values else None,
            "mean": sum(values) / len(values) if values else None,
            "last": values[-1] if values else None,
            "readiness": readiness,
            "units_validated": False,
            "warnings": ["Descriptive statistics only; units and sampling are unverified."],
        }
    )


def md_analysis_rdf_from_distances(arguments: JsonDict) -> JsonDict:
    readiness = md_analysis_readiness_gate(arguments)
    if readiness["status"] != "PASS":
        return md_analysis_blocked_payload(readiness)
    if len(arguments["distances"]) > 100_000:
        raise ValueError("distance count exceeds local analysis limit of 100000")
    distances = [float(value) for value in arguments["distances"]]
    bin_width = float(arguments["bin_width"])
    r_max = float(arguments["r_max"])
    if not all(math.isfinite(value) and value > 0 for value in (bin_width, r_max)):
        raise ValueError("bin_width and r_max must be finite and positive")
    if any(not math.isfinite(value) or value < 0 for value in distances):
        raise ValueError("distances must be finite and nonnegative")
    from bisect import bisect_right
    from decimal import ROUND_CEILING, Decimal

    # Generate the reported and searched edges from the same decimal grid.
    # int(0.3 / 0.1) is 2 and ceil(0.14 / 0.01) is 15 in binary floating point.
    width = Decimal(str(bin_width))
    ratio = Decimal(str(r_max)) / width
    if ratio > 100_000:
        raise ValueError("histogram exceeds local bin limit of 100000")
    bin_count = int(ratio.to_integral_value(rounding=ROUND_CEILING))
    edges = [float(i * width) for i in range(bin_count)]
    counts = [0] * bin_count
    for distance in distances:
        if 0 <= distance < r_max:
            counts[bisect_right(edges, distance) - 1] += 1
    edges.append(r_max)
    bins = [
        {"r_min": edges[i], "r_max": edges[i + 1], "count": counts[i]}
        for i in range(bin_count)
    ]
    return md_boundary_payload(
        {
            "status": "ok",
            "distance_count": len(distances),
            "analysis_kind": "pair_distance_histogram",
            "normalized": False,
            "units_validated": False,
            "warnings": [
                "Raw counts only; no density/shell normalization, particle selection or PBC validation."
            ],
            "bins": bins,
            "readiness": readiness,
        }
    )


def _inline_msd_xvg(text: str, parameters: MsdFitParameters, index: int | None) -> JsonDict:
    """Use the same verified artifact parser as collected GROMACS output."""
    from chem_compute_core.contracts import ArtifactBundle, ArtifactReceipt
    from chem_compute_md.local_output import parse_md_artifacts

    if not 0 < len(text) <= 1_000_000:
        raise ValueError("invalid_xvg_text_length")
    contents = text.encode("utf-8")
    with tempfile.TemporaryDirectory(prefix="msd-") as root:
        path = Path(root) / "msd.xvg"
        path.write_bytes(contents)
        receipt = ArtifactReceipt(
            artifact_id="xvg.msd", uri=str(path), sha256=hashlib.sha256(contents).hexdigest(),
            byte_size=len(contents), media_type="text/plain", role="analysis",
        )
        return parse_md_artifacts(
            ArtifactBundle(run_id="run.msd", artifacts=[receipt]),
            include_plot_data=True, msd_fit_parameters=parameters, msd_series_index=index,
        ).data["files"][0]


def md_analysis_diffusion_from_msd(arguments: JsonDict) -> JsonDict:
    readiness = md_analysis_readiness_gate(arguments)
    if readiness["status"] != "PASS":
        return md_analysis_blocked_payload(readiness)
    from chem_compute_md.msd_fit import MsdFitParameters, cubic_size_sensitivity, fit_msd

    fields = MsdFitParameters.model_fields
    parameters = MsdFitParameters.model_validate(
        {k: arguments[k] for k in fields if k in arguments}
    )
    report = arguments.get("msd_report")
    if bool(report) != arguments.get("execute",False) or (report and "xvg_files" not in arguments):
        raise ValueError("msd_report requires xvg_files and execute=true")
    if "xvg_files" in arguments or "project_root" in arguments:
        from chem_compute_md.msd_xvg_files import compare_files

        if not arguments.get("project_root") or not arguments.get("xvg_files") or {
            "time", "msd", "xvg_text", "finite_size"
        }.intersection(arguments):
            raise ValueError("ambiguous_msd_file_input")
        paths = _project_paths(arguments["project_root"])
        try:
            destination = paths.destination(report["destination"]) if report else None
        except FileExistsError as exc:
            raise ValueError("MSD destination_already_exists") from exc
        result = compare_files(
            arguments["xvg_files"], paths.file,
            parameters, arguments.get("xvg_series_index"),
        )
        if destination is not None and report and result["status"]=="ok":
            from chem_compute_md.msd_xvg_report import write_xvg_report

            result = write_xvg_report(destination, result, readiness, report.get("compact",False))
        return md_boundary_payload(dict(readiness=readiness, **result))
    source: JsonDict = {}
    if "xvg_text" in arguments:
        if {"time", "msd"}.intersection(arguments):
            raise ValueError("ambiguous_msd_input")
        parsed = _inline_msd_xvg(
            arguments["xvg_text"], parameters, arguments.get("xvg_series_index")
        )
        diagnostic = parsed["msd_fit_diagnostics"]
        source["plot_data"] = parsed["plot_data"]
        if diagnostic["status"] != "estimated":
            return md_boundary_payload({
                **source, "status": "BLOCK", "blockers": [diagnostic["reason"]],
                "analysis_kind": "msd_fit_diagnostics", "msd_fit_diagnostics": diagnostic,
                "units_validated": False, "declared_unit_conversion_validated": False,
                "readiness": readiness,
            })
    else:
        if "xvg_series_index" in arguments or not {"time", "msd"}.issubset(arguments):
            raise ValueError("invalid_msd_input")
        if max(len(arguments["time"]), len(arguments["msd"])) > 100_000:
            raise ValueError("MSD point count exceeds local analysis limit of 100000")
        diagnostic = fit_msd(arguments["time"], arguments["msd"], parameters)
        if diagnostic["status"] != "estimated":
            raise ValueError(diagnostic["reason"])
    if "finite_size" in arguments:
        diagnostic["finite_size_sensitivity"] = cubic_size_sensitivity(
            arguments["finite_size"], parameters, diagnostic,
        )
    return md_boundary_payload(
        {
            "status": "ok",
            **source,
            "analysis_kind": "msd_fit_diagnostics",
            "estimate_only": True,
            "units_validated": False,
            "declared_unit_conversion_validated": True,
            "readiness": readiness,
            "msd_fit_diagnostics": diagnostic,
            "warnings": [
                "Declared units converted; source unit correctness, diffusion regime, PBC, "
                "correlation, uncertainty and finite-size corrections are unverified."
            ],
        }
    )


def md_analysis_free_energy(arguments: JsonDict) -> JsonDict:
    readiness = md_analysis_readiness_gate(arguments)
    if readiness["status"] != "PASS":
        return md_analysis_blocked_payload(readiness)
    from chem_compute_md.free_energy import (
        FreeEnergyIdentifiabilityError,
        estimate,
        estimate_gromacs_dhdl,
        mbar_delta,
    )
    options = {key: value for key, value in arguments.items() if not key.endswith("_ref")}
    project = options.pop("project_root", None)
    report = options.pop("dhdl_report", None)
    destination = None
    try:
        if bool(report) != options.pop("execute", False) or (report and not project):
            raise ValueError("dhdl_report requires project_root and execute=true; no other writes supported")
        dhdl_exclusions = []
        if "gromacs_dhdl_collections" in options:
            from chem_compute_md.gromacs_dhdl_handoff import combine_collections

            if not project or {"gromacs_lambda_states","gromacs_dhdl_windows"}.intersection(options):
                raise ValueError("use project_root and either collected DHDL inputs or explicit windows")
            assembled = combine_collections(options.pop("gromacs_dhdl_collections"))
            dhdl_exclusions = assembled.pop("dhdl_exclusions")
            options.update(assembled)
        if project:
            if "gromacs_lambda_states" not in options:
                raise ValueError("DHDL project reports require native GROMACS lambda states")
            paths = _project_paths(project)
            windows = []
            for row in options["gromacs_dhdl_windows"]:
                item = {**row, "path":str(paths.file(row["path"]))}
                if "continuations" in row:
                    item["continuations"] = [
                        {**part, "path":str(paths.file(part["path"]))}
                        for part in row["continuations"]
                    ]
                windows.append(item)
            options["gromacs_dhdl_windows"] = windows
            if report:
                try:
                    destination = paths.destination(report["destination"])
                except FileExistsError as exc:
                    raise ValueError("DHDL destination_already_exists") from exc
        if "gromacs_lambda_states" in options:
            result = estimate_gromacs_dhdl(options)
            if dhdl_exclusions:
                result["dhdl_exclusions"] = dhdl_exclusions
            if report and destination is not None:
                from chem_compute_md.dhdl_report import write_dhdl_report

                result = write_dhdl_report(destination, result, readiness, report.get("compact", False))
        elif options.get("method") == "mbar":
            result = mbar_delta(options)
        else:
            result = estimate(options)
    except FreeEnergyIdentifiabilityError as exc:
        return md_boundary_payload(
            {
                "status": "blocked",
                "readiness": readiness,
                "blockers": ["free_energy_not_identifiable"],
                "identifiability": exc.diagnostic,
                "diagnostic": str(exc),
                "scientific_qualification_passed": False,
            }
        )
    except (ValueError, OSError) as exc:
        return md_boundary_payload(
            {
                "status": "blocked",
                "readiness": readiness,
                "blockers": ["invalid_free_energy_input"],
                "diagnostic": str(exc),
                "scientific_qualification_passed": False,
            }
        )
    return md_boundary_payload({"status":"ok", "readiness":readiness, **result})


def md_analysis_transport_properties(arguments: JsonDict) -> JsonDict:
    readiness = md_analysis_readiness_gate(arguments)
    if readiness["status"] != "PASS":
        return md_analysis_blocked_payload(readiness)
    from chem_compute_md.transport_properties import analyze_transport
    options = dict(arguments)
    method = options.pop("method")
    report = options.pop("gk_report", None)
    project = options.pop("project_root", None)
    spec = options.pop("shear_xvg", None)
    lammps = options.pop("lammps_shear", None)
    trr = options.pop("trr_current", None)
    collection = options.pop("trr_collection",None)
    if "openmm_current" in options:
        if collection:
            raise ValueError("choose one source for charge current")
        collection = options.pop("openmm_current")
    dump = options.pop("lammps_current", None)
    saved = options.pop("gk_saved", None)
    paired = options.pop("paired_helfand", False)
    if paired and (
        method != "green_kubo" or not (spec or lammps or trr or collection or dump or saved)
        or (spec and "runs" in spec) or options.get("variable_volume")
        or "plateau_window_ps" not in options
        or (not saved and not 2 <= options.get("max_lag", 0) <= 1024)
        or {"fit_start_ps", "fit_end_ps", "gk_stream_state", "gk_stream_states"}.intersection(options)
    ):
        raise ValueError("paired_helfand needs plateau_window_ps as the only fit window, and a fixed-volume GK file source (max_lag 2-1024) or gk_saved archives with paired moments")
    if saved and (method != "green_kubo" or spec or lammps or trr or collection or dump):
        raise ValueError("review saved Green-Kubo archives without new trajectory sources")
    if (lammps or trr or collection or dump) and (
        spec or sum(map(bool, (lammps, trr, collection, dump))) != 1 or ((lammps or collection) and method != "green_kubo")
        or options.get("property") != ("viscosity" if lammps else "conductivity")
        or not 1 <= options.get("max_lag",0) <= 1024
        or options.get("variable_volume")
        or {"volume_nm3","observable","time_ps","flux","replicas","gk_stream_state","gk_stream_states",
            "current_contributors","observable_unit","flux_unit"}.intersection(options)
    ):
        raise ValueError("use one fixed-volume source, LAMMPS shear (Green-Kubo) or TRR/LAMMPS current, max_lag <= 1024")
    supplied = bool(spec or lammps or trr or collection or dump or saved)
    if bool(report) != options.pop("execute",False):
        raise ValueError("gk_report requires execute=true; no other writes supported")
    if bool(project) != bool(report or supplied):
        raise ValueError("project_root is required with a transport file or gk_report")
    paths = _project_paths(project) if project else None
    destination = None
    if report and paths is not None:
        if method!="green_kubo" or not (supplied or "gk_stream_states" in options) or (
            spec and (not 1<=options.get("max_lag",0)<=1024 or "gk_stream_state" in options)
        ):
            raise ValueError("gk_report requires complete gk_stream_states or standalone file source with explicit max_lag <=1024")
        try:
            destination = paths.destination(report["destination"])
        except FileExistsError as exc:
            raise ValueError("Green-Kubo destination_already_exists") from exc
        page = options.get("curve_page", {"limit":128} if supplied else None)
        options["curve_page"] = {"limit":1025}
    if (saved or collection) and paths is not None:
        if collection:
            from chem_compute_md.trr_current import review_collection

            result = review_collection(paths.file, collection, options, analyze_transport, paired=paired)
        else:
            from chem_compute_md.gk_saved import review_archives

            result = review_archives(paths.file, saved, options, paired=paired)
        if destination is None:
            from chem_compute_md.gk_report import page_curves

            page_curves(result, options.get("curve_page", {"limit":128}))
    elif spec and paths is not None and "runs" in spec:
        from chem_compute_md.shear_xvg import review_shear_runs

        result = review_shear_runs(paths.file, spec["runs"], method, options, analyze_transport)
    else:
        source = None
        if (trr or dump) and paths is not None:
            if dump:
                from chem_compute_md.lammps_current import current_inputs
            else:
                from chem_compute_md.trr_current import current_inputs

            series, source = current_inputs(paths.file, dump or trr)
            if method == "einstein_helfand":
                series["flux"] = series.pop("observable")
                series["flux_unit"] = series.pop("observable_unit")
            options.update(series)
            options.setdefault("curve_page", {"limit": 128})
        elif lammps and paths is not None:
            from chem_compute_md.lammps_thermo import shear_inputs

            series, source = shear_inputs(
                _lammps_logs(lammps, paths), lammps["column"], lammps.get("production_start_ps", 0)
            )
            options.update(series)
            options.setdefault("curve_page", {"limit": 128})
        elif spec and paths is not None:
            from chem_compute_md.shear_xvg import load_shear

            options, source = load_shear(paths.file(spec["path"]), spec, method, options)
        result = analyze_transport(method, options)
        if paired:
            from chem_compute_md.transport_properties import paired_helfand

            result["paired_helfand"] = paired_helfand(options, result)
        if source:
            result["current_source" if trr or dump else "shear_source"] = source
    if destination is not None:
        from chem_compute_md.gk_report import write_gk_report

        write_gk_report(destination,result,readiness,page)
        if paths is not None and (saved or collection or (spec and "runs" in spec)):
            archive = destination / "analysis.json"
            if archive.stat().st_size <= 32 * 1024**2:
                reference = dict(
                    path=archive.relative_to(paths.root).as_posix(),
                    sha256=result["report"]["file_sha256"]["analysis.json"],
                )
                if result.get("replicas"):
                    result["report"]["gk_saved"] = dict(ensemble=reference)
                elif result.get("replica_id"):
                    reference["replica_id"] = result["replica_id"]
                    if result.get("trajectory_ref"):
                        reference["trajectory_ref"] = result["trajectory_ref"]
                    result["report"]["gk_saved"] = dict(runs=[reference])
    return md_boundary_payload({"status":"ok", "readiness":readiness, **result})


def md_analysis_readiness_gate(arguments: JsonDict) -> JsonDict:
    required_ref_fields = [
        "topology_ref",
        "force_field_ref",
        "method_profile_ref",
        "sampling_ref",
    ]
    refs = {field: optional_string(arguments.get(field)) for field in required_ref_fields}
    missing = [field for field, value in refs.items() if not value]
    mode = active_execution_mode() or configured_execution_mode()
    blockers = (
        ["md_analysis_readiness_refs_missing"]
        if missing and mode is ExecutionMode.CONTROLLED
        else []
    )
    return md_boundary_payload(
        {
            "status": "PASS" if not blockers else "BLOCK",
            "execution_mode": mode.value,
            **refs,
            "missing_refs": missing,
            "references_validated": False,
            "blockers": blockers,
            "qualification_boundary": (
                "Local arithmetic only; controlled mode checks reference presence, not validity. "
                "Units, trajectory/PBC handling, sampling and scientific qualification are unverified."
            ),
        }
    )


def md_analysis_blocked_payload(readiness: JsonDict) -> JsonDict:
    return md_boundary_payload(
        {
            "status": "BLOCK",
            "readiness": readiness,
            "missing_refs": readiness.get("missing_refs", []),
            "blockers": readiness.get("blockers", []),
        }
    )


def md_boundary_payload(
    payload: JsonDict, *, evidence_ceiling: str = "developer_tool_md_analysis_only"
) -> JsonDict:
    result = dict(payload)
    result.setdefault("evidence_ceiling", evidence_ceiling)
    result.setdefault("qualification_boundary", "MD MCP developer-tool evidence only")
    result["can_promote_to_success"] = False
    result["can_promote_to_claim_evidence"] = False
    result["publication_ready"] = False
    result.setdefault("blockers", [])
    return result


def read_rows(
    path: Path, delimiter: str | None, *, required_column: str | None = None
) -> list[dict[str, str]]:
    raw_text = path.read_text(encoding="utf-8", errors="replace")
    text = raw_text.splitlines()
    if required_column is not None:
        # Energy summaries must account for every nonempty data record. Keep
        # the helper's original permissive mode for any other callers.
        record_start = True

        def data_lines():
            nonlocal record_start
            for line in raw_text.splitlines(keepends=True):
                if record_start and (not line.strip() or line.lstrip().startswith("#")):
                    continue
                record_start = False
                yield line

        records = (
            csv.reader(data_lines(), delimiter=delimiter, strict=True)
            if delimiter
            else (re.split(r"\s+", line.strip()) for line in data_lines())
        )
        header = None
        rows = []
        try:
            for values in records:
                # csv.reader has finished a logical record. Until it yields
                # again, continuation lines belong to the same quoted field.
                record_start = True
                if not values:
                    continue
                if header is None:
                    header = values
                    if header.count(required_column) != 1:
                        raise ValueError("energy_table_column_missing")
                    continue
                if len(values) != len(header):
                    raise ValueError("energy_table_row_incomplete")
                rows.append(dict(zip(header, values, strict=True)))
        except csv.Error as exc:
            raise ValueError("energy_table_row_incomplete") from exc
        if header is None:
            raise ValueError("energy_table_column_missing")
        return rows
    if delimiter:
        return list(csv.DictReader(text, delimiter=delimiter))
    header = re.split(r"\s+", text[0].strip())
    rows = []
    for line in text[1:]:
        values = re.split(r"\s+", line.strip())
        if len(values) == len(header):
            rows.append(dict(zip(header, values, strict=True)))
    return rows
