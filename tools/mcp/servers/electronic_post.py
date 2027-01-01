from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
import shutil
import tempfile
import zlib
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING

from chem_mcp_shared import (
    B_DRIVE_MAIN_PYTHON,
    B_DRIVE_MAIN_SCRIPTS,
    B_DRIVE_PYPROCAR_PYTHON,
    B_DRIVE_PYPROCAR_SCRIPTS,
    JsonDict,
    ToolSpec,
    environment_command,
    local_command_path,
    object_schema,
    run_process,
)

if TYPE_CHECKING:
    from chem_compute_vasp.electronic_descriptors import VerifiedFile

MAIN_PYTHON = str(B_DRIVE_MAIN_PYTHON)
MAIN_SCRIPTS = B_DRIVE_MAIN_SCRIPTS
PYPROCAR_PYTHON = str(B_DRIVE_PYPROCAR_PYTHON)
PYPROCAR_SCRIPTS = B_DRIVE_PYPROCAR_SCRIPTS
FREQUENCY_FILES = ("band.yaml", "mesh.yaml", "qpoints.yaml", "phonopy.yaml")


def source_schema() -> JsonDict:
    schema: JsonDict = object_schema(
        {
            "id": {"type": "string", "minLength": 1},
            "path": {"type": "string"},
            "source_sha256": {"type": "string", "pattern": "^[0-9a-fA-F]{64}$"},
        },
        ["id", "path", "source_sha256"],
    )
    return schema


def dos_schema():
    sample = source_schema()
    digest = {"type": "string", "pattern": "^[a-fA-F0-9]{64}$"}
    attachment = object_schema(
        {"path": {"type": "string", "minLength": 1}, "sha256": digest}, ["path"]
    )
    sample["properties"].update(
        evidence=object_schema(
            {
                "structure": {
                    **attachment,
                    "description": "Ordered POSCAR or CONTCAR matching XML final geometry.",
                },
                "receipt": {
                    **attachment,
                    "description": "Local ExecutionAttemptRecord or ArtifactReceiptModel JSON with metadata.task_id.",
                },
                "potcar_sha256": {
                    **digest,
                    "description": "Declared digest only. No POTCAR content.",
                },
            }
        ),
        task_id={
            "type": "string",
            "minLength": 1,
            "description": "Caller-supplied upstream task identifier.",
        },
        site_atoms={
            "type": "object",
            "additionalProperties": {
                "type": "array",
                "minItems": 1,
                "uniqueItems": True,
                "items": {"type": "integer", "minimum": 1},
            },
        },
    )
    selection = object_schema(
        {
            "mapped": {
                "type": "boolean",
                "description": "Require this site's one-based atom list in each sample.site_atoms. Do not combine with atoms.",
            },
            "site": {"type": "string", "minLength": 1},
            "element": {"type": "string"},
            "atoms": {
                "type": "array",
                "minItems": 1,
                "uniqueItems": True,
                "items": {"type": "integer", "minimum": 1},
            },
            "orbital": {
                "type": "string",
                "description": "total, ldos (all available on-site projectors), s/p/d/f or pymatgen orbital name such as px, dz2, dx2",
            },
        },
        ["site", "orbital"],
    )
    schema = object_schema(
        {
            "samples": {"type": "array", "minItems": 1, "maxItems": 10000, "items": sample},
            "sample_manifest": {
                **source_schema(),
                "description": "For observation shards, a hash-bound local JSON array of DOS sample records.",
            },
            "selections": {"type": "array", "minItems": 1, "maxItems": 32, "items": selection},
            "window_ev": {
                "type": "array",
                "minItems": 2,
                "maxItems": 2,
                "items": {"type": "number"},
            },
            "near_fermi_ev": {"type": "number", "exclusiveMinimum": 0},
            "persistent_cache": {
                "type": "boolean",
                "description": "Reuse verified observations under CHEM_COMPUTE_EVIDENCE_ROOT.",
            },
            "curves": {"type": "boolean"},
            "grid_check": {
                "type": "boolean",
                "description": "Compare full and half-resolution DOS integrals; this only tests sensitivity to grid thinning.",
            },
            "matrix_spin": {
                "type": "string",
                "enum": ["resolved", "combined"],
                "description": "Combined uses unpolarized DOS or up+down before computing moments. Default resolved.",
            },
            "comparable_subsets": {
                "type": "boolean",
                "description": "Return separate strict DOS matrices and feature CSVs by compatible method, reference, available selections and atom counts. Never concatenate groups. For dataset use detail=true.",
            },
            "feature_matrix": {
                "type": "boolean",
                "description": "Return ordered JSON, method compatibility, missing reasons and feature-only CSV for complete compatible batches. Labels and group splits remain separate.",
            },
        },
        ["selections", "window_ev", "near_fermi_ev"],
    )
    schema["oneOf"] = [{"required": ["samples"]}, {"required": ["sample_manifest"]}]
    return schema


def optical_constants_schema():
    return object_schema({
        "model": {"enum": ["bulk", "sheet"]},
        "surface_normal": {
            "type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "number"},
        },
        "vacuum_axis_1based": {"type": "integer", "minimum": 1, "maximum": 3},
    }, ["model", "surface_normal"])


def analysis_schema():
    sample = source_schema()
    optical_reference = source_schema()
    optical_reference["properties"]["response"] = {"type": "string"}
    direct_gap_gw = source_schema()
    direct_gap_gw["properties"]["gw_iteration"] = {"type": "integer", "minimum": 1}
    sample["properties"].update(
        scf=source_schema(),
        kind={
            "type": "string",
            "enum": ["bands", "optics", "gw", "bse", "dfpt", "piezoelectric", "wannier_eig", "many_body_input", "boltzwann", "boltztrap2"],
            "description": "Default bands. XML for bands, optics, BSE and dfpt. OUTCAR for GW and piezoelectric, .eig for Wannier, .wpout for BoltzWann and native .btj for BoltzTraP2. INCAR is used for many_body_input.",
        },
        relaxation_time_fs={
            "type": "number", "exclusiveMinimum": 0,
            "description": "BoltzTraP2 uniform_tau only. Caller-declared constant relaxation time in fs for scaling native sigma/tau and open-circuit kappa/tau.",
        },
        response={
            "type": "string",
            "description": "Exact dielectricfunction comment for multiple spectra.",
        },
        polarization={
            "type": "array",
            "items": {"type": "number"},
            "minItems": 3,
            "maxItems": 3,
            "description": "Required Cartesian direction for optics.",
        },
        photon_window_ev={
            "type": "array", "minItems": 2, "maxItems": 2,
            "items": {"type": "number", "minimum": 0},
            "description": "Optics only. Integrate projected dielectric loss inside a covered interval and retain native points in that interval.",
        },
        max_photon_step_ev={
            "type": "number", "exclusiveMinimum": 0,
            "description": "Optics only. Reject a native interpolation segment wider than this bound within the photon window.",
        },
        optical_regime={
            "type": "string", "enum": ["metal", "insulator", "unknown"],
            "description": "Optics only. Caller-declared metallic regime suppresses interpretation of a finite static limit.",
        },
        optical_reference={
            **optical_reference,
            "description": "Optics only. Hash-bound independent-particle XML for comparison with a BSE spectrum on the same ordered geometry.",
        },
        optical_constants=optical_constants_schema(),
        direct_gap_ev={
            "type": "number", "minimum": 0,
            "description": "BSE only. Independently verified direct gap on the same ordered k-point and geometry convention.",
        },
        direct_gap_source={"type": "string", "minLength": 1},
        direct_gap_gw={
            **direct_gap_gw,
            "description": "BSE only. Hash-bound collinear GW OUTCAR from the same declared geometry and ordered k-grid.",
        },
        bright_strength_min={
            "type": "number", "minimum": 0,
            "description": "BSE only. Identify the lowest positive transition whose stored oscillator strength exceeds this cutoff.",
        },
        gw_iteration={
            "type": "integer", "minimum": 1,
            "description": "GW only. Select the numbered QP iteration as printed by VASP.",
        },
        transport_tables=object_schema({
            "conductivity": source_schema(), "seebeck": source_schema(), "heat_current_coefficient": source_schema(),
        }),
        transport_analysis=object_schema({
            "direction": {
                "type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "number"},
                "description": "Cartesian projection direction. Must lie in the periodic plane for 2D data.",
            },
            "chemical_potential_window_ev": {
                "type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "number"},
            },
            "temperature_window_k": {
                "type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "number", "exclusiveMinimum": 0},
            },
            "offset": {"type": "integer", "minimum": 0},
            "limit": {"type": "integer", "minimum": 1, "maximum": 1000},
            "encoding": {"type": "string", "enum": ["json", "csv"]},
            "sort_by": {"enum": ["native", "temperature", "carrier_concentration"]},
            "coordinate_mode": {
                "enum": ["native", "carrier_targets"],
                "description": "Use the native transport grid or evaluate each valid carrier reference target.",
            },
            "transport_mu_interpolation": {
                "enum": ["exact", "linear"],
                "description": "For carrier_targets only. Linear interpolation requires a bracket at the same temperature.",
            },
            "lattice_temperature_interpolation": {"enum": ["exact", "linear"]},
            "lattice_phono3py": object_schema({
                "source": source_schema(),
                "unit": {"const": "W/m/K"},
                "solver": {"enum": ["lbte", "rta"]},
                "material_id": {"type": "string", "minLength": 1},
                "electronic_source_sha256": {"type": "string", "pattern": "^[a-fA-F0-9]{64}$"},
                "electronic_volume_angstrom3": {
                    "type": "number", "exclusiveMinimum": 0,
                    "description": "Electronic source cell volume for explicit pairing with a primitive_cell receipt. .btj supplies this directly.",
                },
                "primitive_cell": object_schema({
                    "phono3py_yaml": {"type": "string", "minLength": 1},
                    "yaml_sha256": {"type": "string", "pattern": "^[a-fA-F0-9]{64}$"},
                    "kappa_sha256": {"type": "string", "pattern": "^[a-fA-F0-9]{64}$"},
                    "volume_angstrom3": {"type": "number", "exclusiveMinimum": 0},
                    "volume_tolerance_angstrom3": {"type": "number", "minimum": 0},
                }, ["phono3py_yaml", "yaml_sha256", "kappa_sha256", "volume_angstrom3", "volume_tolerance_angstrom3"]),
                "phonon_to_electronic_rotation": {
                    "type": "array", "minItems": 3, "maxItems": 3, "items": {
                        "type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "number"},
                    },
                },
            }, ["source", "unit", "material_id", "electronic_source_sha256"]),
            "lattice_thermal_conductivity": {
                "type": "object",
                "properties": {
                    "temperatures_k": {"type": "array", "minItems": 1, "items": {"type": "number"}},
                    "values_w_m_k": {"type": "array", "minItems": 1, "items": {"type": "number", "minimum": 0}},
                    "unit": {"const": "W/m/K"},
                    "source": {"type": "string", "minLength": 1},
                    "source_sha256": {"type": "string", "pattern": "^[a-fA-F0-9]{64}$"},
                },
                "required": ["temperatures_k", "values_w_m_k", "unit", "source", "source_sha256"],
                "additionalProperties": False,
            },
            "carrier_reference": {
                "type": "object",
                "properties": {
                    "unit": {"const": "cm^-3"},
                    "energy_reference": {"enum": ["backend_native", "wannier_native", "relative_to_fermi"]},
                    "offset_to_wannier_ev": {"type": "number"},
                    "interpolation": {"enum": ["exact", "linear_mu"]},
                    "source": {"type": "string", "minLength": 1},
                    "source_sha256": {"type": "string", "pattern": "^[a-fA-F0-9]{64}$"},
                    "values": {"type": "array", "items": {
                        "type": "object",
                        "properties": {
                            "chemical_potential_ev": {"type": "number"},
                            "temperature_k": {"type": "number", "exclusiveMinimum": 0},
                            "carrier_type": {"enum": ["electron", "hole", "intrinsic", "unknown"]},
                            "concentration_cm3": {"type": "number", "minimum": 0},
                        },
                        "required": ["chemical_potential_ev", "temperature_k", "carrier_type", "concentration_cm3"],
                        "additionalProperties": False,
                    }},
                },
                "required": ["unit", "source", "source_sha256", "values"],
                "additionalProperties": False,
            },
            "carrier_dos": object_schema({
                "source": source_schema(),
                "volume_angstrom3": {"type": "number", "exclusiveMinimum": 0},
                "fermi_ev": {"type": "number"},
                "offset_to_wannier_ev": {
                    "type": "number",
                    "description": "Transport-native coordinate corresponding to the DOS Fermi level. Defaults to the .btj Fermi energy for BoltzTraP2 or zero for BoltzWann.",
                },
                "spin_degeneracy": {"type": "number", "enum": [1, 2]},
                "targets": {
                    "type": "array", "minItems": 1, "maxItems": 1000,
                    "items": {
                        "type": "object",
                        "properties": {
                            "temperature_k": {"type": "number", "exclusiveMinimum": 0},
                            "carrier_type": {"enum": ["electron", "hole", "intrinsic"]},
                            "concentration_cm3": {"type": "number", "minimum": 0},
                            "concentrations_cm3": {
                                "type": "array", "minItems": 1, "maxItems": 1000,
                                "items": {"type": "number", "minimum": 0},
                            },
                            "concentration_scan": object_schema({
                                "start_cm3": {"type": "number", "minimum": 0},
                                "stop_cm3": {"type": "number", "minimum": 0},
                                "count": {"type": "integer", "minimum": 2, "maximum": 1000},
                                "spacing": {"enum": ["linear", "log"]},
                            }, ["start_cm3", "stop_cm3", "count"]),
                        },
                        "required": ["temperature_k", "carrier_type"],
                        "additionalProperties": False,
                        "oneOf": [
                            {"required": ["concentration_cm3"]},
                            {"required": ["concentrations_cm3"]},
                            {"required": ["concentration_scan"]},
                        ],
                    },
                },
            }, ["source", "volume_angstrom3", "targets"]),
        }),
        input_context=object_schema(
            {
                "vasp_version": {"type": "string", "pattern": r"^\d+\.\d+(?:\.\d+[a-z]?)?$"},
                "system": {"type": "string", "enum": ["metal", "insulator", "slab", "molecule", "unknown"]},
                "artifacts": object_schema({
                    "wavecar": source_schema(), "waveder": source_schema(), "screened_kernel": source_schema(),
                }),
            },
            ["vasp_version"],
        ),
        kpath={
            "type": "string",
            "description": "Optional reciprocal line-mode KPOINTS text to verify against XML.",
        },
        degeneracy_ev={
            "type": "number",
            "minimum": 0,
            "description": "Group states at the same k-point by maximum energy spread and sum scalar projection weights.",
        },
        projection=object_schema(
            {"atom": {"type": "integer", "minimum": 1}, "orbital": {"type": "string"}},
            ["atom", "orbital"],
        ),
        next=object_schema(
            {
                "target": {"type": "string", "enum": ["scf", "bands", "dos"]},
                "mesh": {
                    "type": "array",
                    "items": {"type": "integer", "minimum": 1},
                    "minItems": 3,
                    "maxItems": 3,
                },
                "centering": {
                    "type": "string", "enum": ["Gamma", "Monkhorst", "Monkhorst-Pack"],
                    "description": "SCF/DOS regular grid; defaults to Gamma. Use input_settings.kpoints from vasp_validate_input_set.",
                },
                "shift": {
                    "type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3,
                    "description": "Explicit fifth KPOINTS line in mesh units, not the intrinsic even-grid MP offset. Defaults to zero.",
                },
                "periodic_boundary_flags": {
                    "type": "array", "items": {"type": "boolean"}, "minItems": 3, "maxItems": 3,
                    "description": "Physical periodic axes a, b, c. Do not infer from the VASP supercell.",
                },
                "kpath": {"type": "string", "description": "Reciprocal line-mode KPOINTS text."},
                "nedos": {"type": "integer", "minimum": 2},
                "directory": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Local input directory within workdir. Preview by default.",
                },
                "potcar": source_schema(),
                "structure": source_schema(),
                "scf_outputs": {
                    "type": "array",
                    "uniqueItems": True,
                    "items": {"type": "string", "enum": ["all_electron_density", "local_potential", "elf", "lobster"]},
                },
                "charge": object_schema(
                    {
                        "path": {"type": "string"},
                        "source_sha256": {"type": "string", "pattern": "^[a-fA-F0-9]{64}$"},
                    },
                    ["path", "source_sha256"],
                ),
            },
            ["target"],
        ),
    )
    return object_schema(
        {
            "persistent_cache": {
                "type": "boolean",
                "description": "Reuse verified observations under CHEM_COMPUTE_EVIDENCE_ROOT.",
            },
            "samples": {"type": "array", "minItems": 1, "maxItems": 16, "items": sample},
            "detail": {"type": "boolean"},
        },
        ["samples"],
    )


def doscar_schema():
    labels = {
        "type": "array", "minItems": 1, "maxItems": 16, "uniqueItems": True,
        "items": {"type": "string", "minLength": 1},
    }
    return object_schema(
        {
            "source": source_schema(),
            "structure": source_schema(),
            "compare_xml": object_schema({"source": source_schema()}, ["source"]),
            "projection": object_schema(
                {
                    "atoms": {
                        "type": "array", "minItems": 1, "uniqueItems": True,
                        "items": {"type": "integer", "minimum": 1},
                    },
                    "element": {"type": "string", "minLength": 1},
                    "orbital_columns": labels,
                    "orbitals": labels,
                    "spin_mode": {"type": "string", "enum": ["scalar", "collinear", "noncollinear"]},
                },
                ["orbital_columns", "orbitals", "spin_mode"],
            ),
            "window_ev": {
                "type": "array", "minItems": 2, "maxItems": 2,
                "items": {"type": "number"},
            },
            "near_fermi_ev": {"type": "number", "exclusiveMinimum": 0},
            "curves": {"type": "boolean"},
            "normalization_check": {
                "type": "boolean",
                "description": "Compare selected and cell DOS integrals with the native cell integrated-DOS change.",
            },
            "occupied": {
                "type": "boolean",
                "description": "Integrate the requested window below E_F as a zero-temperature spectral proxy.",
            },
            "persistent_cache": {"type": "boolean"},
        },
        ["source", "window_ev"],
    )


def adsorption_endpoint_schema() -> JsonDict:
    index = {"type": "integer", "minimum": 1}
    distance = {"type": "number", "exclusiveMinimum": 0}
    return object_schema(
        {
            "initial": object_schema(
                {
                    "path": {"type": "string", "minLength": 1},
                    "sha256": {"type": "string", "pattern": "^[a-fA-F0-9]{64}$"},
                },
                ["path", "sha256"],
            ),
            "periodic_boundary_flags": {
                "type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "boolean"},
                "description": "Two periodic directions in lattice order; one lattice direction is nonperiodic.",
            },
            "surface_contact": object_schema(
                {
                    "max_distance_angstrom": distance,
                    "equivalent_sites_1based": {
                        "type": "array",
                        "items": {"type": "array", "items": index, "minItems": 2, "uniqueItems": True},
                    },
                },
                ["max_distance_angstrom"],
            ),
            "bonds": {
                "type": "array",
                "items": object_schema(
                    {
                        "i_1based": index, "j_1based": index,
                        "min_ang": {"type": "number", "minimum": 0}, "max_ang": distance,
                    },
                    ["i_1based", "j_1based", "min_ang", "max_ang"],
                ),
            },
            "hydrogen_owners": {
                "type": "array",
                "items": object_schema(
                    {"h_1based": index, "owner_1based": index, "max_ang": distance},
                    ["h_1based", "owner_1based", "max_ang"],
                ),
            },
        },
        ["initial", "periodic_boundary_flags", "surface_contact"],
    )


def dataset_schema():
    identity = {"type": "string", "minLength": 1}
    energy = object_schema(
        {
            "clean": source_schema(),
            "isolated": source_schema(),
            "material_id": identity,
            "configuration_id": identity,
            "rotation_group": identity,
            "coverage_ml": {"type": "number", "exclusiveMinimum": 0},
            "endpoint": {
                **adsorption_endpoint_schema(),
                "description": "Optionally compare the original POSCAR against matched evidence.structure using adsorption.atoms. Exclude changed or unverified endpoints from original-site differences.",
            },
        },
        ["clean", "isolated", "material_id", "configuration_id", "rotation_group", "coverage_ml"],
    )
    window = {
        "type": "array",
        "items": {"type": "number", "minimum": 0, "maximum": 1},
        "minItems": 2,
        "maxItems": 2,
    }
    static_evidence = object_schema(
        {
            "receipts": {
                "type": "object",
                "additionalProperties": source_schema(),
                "description": "Local artifact receipts by actual basename (including .gz), with vasprun.xml as the XML receipt key. Raw VASP outputs share the XML run_ref. Derived metadata carries parent_xml_sha256. Bader/DDEC receipts also carry input_sha256 keyed by the actual density basename.",
            },
            "charge_reference": {"type": "string", "enum": ["valence", "paw_all_electron"]},
            "electron_tolerance_e": {"type": "number", "exclusiveMinimum": 0},
            "ddec_expected_charge_e": {"type": "number"},
        },
        ["receipts", "electron_tolerance_e"],
    )
    vector = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
    bond_labels = {"type": "array", "items": identity, "minItems": 2, "maxItems": 16, "uniqueItems": True}
    axes = object_schema({
        "orbital_axes": {"type": "array", "items": vector, "minItems": 3, "maxItems": 3},
        "spin_axis": vector,
    }, [])
    surface = object_schema({
        "origin_c": {"type": "number", "minimum": 0, "maximum": 1},
        "axis_sign": {"type": "integer", "enum": [-1, 1]},
        "clearance_angstrom": {"type": "number", "exclusiveMinimum": 0},
    }, ["origin_c", "axis_sign", "clearance_angstrom"])
    density_parts = {
        "type": "array", "minItems": 2, "maxItems": 16,
        "items": object_schema({
            "file": {"type": "string", "pattern": "^[a-zA-Z0-9_-][a-zA-Z0-9_.-]*$"},
            "expected_electrons": {"type": "number", "exclusiveMinimum": 0},
            "atoms": {"type": "array", "uniqueItems": True, "minItems": 1, "items": {"type": "integer", "minimum": 1}},
        }, ["file", "atoms"]),
        "description": "Map frozen CHGCAR fragments to one-based atom indices in the combined structure.",
    }
    files = object_schema(
        {
            "directory": {"type": "string"},
            "valence_e": {"type": "array", "items": {"type": "number"}},
            "static_evidence": static_evidence,
            "sha256": {
                "type": "object",
                "additionalProperties": {"type": "string", "pattern": "^[a-fA-F0-9]{64}$"},
            },
            "bond_label": {"type": "string"},
            "bond_labels": bond_labels,
            "density_parts": density_parts,
            "context": object_schema(
                {"material_id": identity, "facet": identity, "magnetic_state": identity},
                ["material_id", "facet", "magnetic_state"],
            ),
            "pair": object_schema(
                {
                    "directory": identity,
                    "facet": identity,
                    "site": identity,
                    "clean_to_adsorbed": {
                        "type": "array",
                        "description": (
                            "One-based adsorbed row for each clean atom. For selected sites (up to 512 substrate "
                            "atoms), check for competing complete same-species mappings with no larger shift per "
                            "atom. See declared_mapping_delta when site membership is ambiguous. Supply "
                            "mapping_analysis to widen the ambiguity tolerance and include coordination."
                        ),
                        "items": {"type": "integer", "minimum": 1},
                        "uniqueItems": True,
                        "minItems": 1,
                    },
                    "max_shift_angstrom": {"type": "number", "minimum": 0},
                    "adsorbed_origin_shift_fractional": {
                        "type": "array", "minItems": 3, "maxItems": 3,
                        "items": {"type": "number", "minimum": -1, "maximum": 1},
                        "description": "Fractional translation added to the adsorbed coordinates for atom mapping.",
                    },
                    "clean_surface": {**surface, "description": "Explicit clean-side slab cut and direction, in the clean cell."},
                    "projection_frames": object_schema(
                        {"clean": axes, "adsorbed": axes}, ["clean", "adsorbed"]
                    ),
                    "mapping_analysis": object_schema(
                        {
                            "ambiguity_angstrom": {"type": "number", "minimum": 0},
                            "neighbor_cutoff_angstrom": {"type": "number", "exclusiveMinimum": 0, "maximum": 10},
                        },
                        ["ambiguity_angstrom", "neighbor_cutoff_angstrom"],
                    ),
                    "allow_rigid_rotation": {
                        "type": "boolean",
                        "description": "Accept a proper rigid rotation of the cell with the same fractional basis.",
                    },
                    "charge_tolerance_e": {"type": "number", "minimum": 0},
                    "valence_e": {"type": "array", "items": {"type": "number"}},
                    "bond_label": identity,
                    "bond_labels": bond_labels,
                    "density_parts": density_parts,
                    "static_evidence": static_evidence,
                    "clean_task_id": identity,
                    "clean": source_schema(),
                    "material_id": identity,
                    "structure": object_schema(
                        {
                            "path": identity,
                            "sha256": {"type": "string", "pattern": "^[a-fA-F0-9]{64}$"},
                        },
                        ["path", "sha256"],
                    ),
                    "band_scf": source_schema(),
                    "sha256": {
                        "type": "object",
                        "additionalProperties": {"type": "string", "pattern": "^[a-fA-F0-9]{64}$"},
                    },
                },
                [
                    "directory",
                    "facet",
                    "site",
                    "clean_to_adsorbed",
                    "max_shift_angstrom",
                    "charge_tolerance_e",
                ],
            ),
            "band_projection": object_schema(
                {"atom": {"type": "integer", "minimum": 1}, "orbital": identity},
                ["atom", "orbital"],
            ),
            "band_scf": source_schema(),
            "energy": {
                **energy,
                "description": "For dataset.study, provide hash-bound clean slab and one isolated CHON adsorbate vasprun.xml relative to workdir. Use the dos_batch XML for the adsorbed cell. IDs and monolayer coverage are declared.",
            },
            "adsorption": object_schema(
                {
                    "parent_id": {"type": "string", "minLength": 1},
                    "substrate_id": {"type": "string", "minLength": 1},
                    "site_label": {"type": "string", "minLength": 1},
                    "atoms": {
                        "type": "array",
                        "minItems": 1,
                        "uniqueItems": True,
                        "items": {"type": "integer", "minimum": 1},
                    },
                    "species": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"type": "string", "enum": ["C", "H", "O", "N"]},
                    },
                },
                ["parent_id", "substrate_id", "site_label", "atoms", "species"],
            ),
        },
        ["directory"],
    )
    return object_schema(
        {
            "components": {
                "type": "array",
                "uniqueItems": True,
                "items": {
                    "type": "string",
                    "enum": [
                        "locpot",
                        "bader",
                        "ddec",
                        "moments",
                        "cohp",
                        "coop",
                        "elf",
                        "chgdiff",
                        "spin_chgdiff",
                        "occupied",
                        "bands",
                    ],
                },
            },
            "windows": object_schema({"lower": window, "upper": window}, ["lower", "upper"]),
            "dos_windows": {
                "type": "array",
                "minItems": 1,
                "maxItems": 12,
                "uniqueItems": True,
                "items": object_schema(
                    {
                        "reference": {
                            "type": "string",
                            "enum": ["fermi", "vacuum_lower", "vacuum_upper"],
                        },
                        "window_ev": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 2,
                            "maxItems": 2,
                        },
                    },
                    ["reference", "window_ev"],
                ),
            },
            "dos_window_diagnostics": {
                "type": "boolean",
                "description": "Include occupied and near-Fermi portions of each DOS window, with decimation sensitivity for the primary moments.",
            },
            "surface": surface,
            "neutrality_tolerance_e": {
                "type": "number",
                "minimum": 0,
                "description": "Reject CHGDIFF values above the absolute integrated charge residual in electrons.",
            },
            "study": object_schema(
                {
                    "metal_site": identity,
                    "near_degenerate_ev": {"type": "number", "minimum": 0},
                    "features": {
                        "type": "array",
                        "items": identity,
                        "uniqueItems": True,
                        "minItems": 1,
                        "maxItems": 32,
                        "description": "Dataset column names for descriptive associations with electronic adsorption energy per cell. Use detail=true for evidence and exports.",
                    },
                },
                ["features"],
            ),
            "max_range_ev": {"type": "number", "minimum": 0},
            "vacuum_density_limit_e_per_angstrom3": {
                "type": "number", "minimum": 0,
                "description": "Require the matching CHGCAR planar density under this limit in each LOCPOT vacuum window.",
            },
            "spectra": object_schema(
                {
                    "selection": object_schema(
                        {
                            "reference": {"enum": ["E-E_F", "E-E_F (LOBSTER)", "photon"]},
                            "window_ev": {
                                "type": "array", "minItems": 2, "maxItems": 2,
                                "items": {"type": "number"},
                            },
                            "atoms_1based": {
                                "type": "array", "minItems": 1, "uniqueItems": True,
                                "items": {"type": "integer", "minimum": 1},
                                "description": "Keep curves whose exact atom set matches. Site sums stay intact.",
                            },
                            "orbitals": {
                                "type": "array", "minItems": 1, "uniqueItems": True, "items": identity,
                            },
                            "quantities": {
                                "type": "array", "minItems": 1, "uniqueItems": True,
                                "items": {"enum": ["dos", "occupation", "projection", "epsilon_real",
                                                   "epsilon_imag", "absorption", "cohp", "icohp",
                                                   "coop", "icoop", "refractive_index", "extinction_coefficient",
                                                   "reflectance", "sheet_conductivity_real", "sheet_conductivity_imag"]},
                            },
                        },
                        ["reference"],
                    ),
                    "polarization": {
                        "type": "array",
                        "minItems": 3,
                        "maxItems": 3,
                        "items": {"type": "number"},
                    },
                    "response": identity,
                    "photon_window_ev": {
                        "type": "array", "minItems": 2, "maxItems": 2,
                        "items": {"type": "number", "minimum": 0},
                    },
                    "max_photon_step_ev": {"type": "number", "exclusiveMinimum": 0},
                    "optical_regime": {"enum": ["metal", "insulator", "unknown"]},
                    "optical_constants": optical_constants_schema(),
                    "offset": {"type": "integer", "minimum": 0},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20000},
                }
            ),
            "grid_policy": {"type": "string", "enum": ["exact", "periodic_fourier"]},
            "density_source_tolerance_e": {
                "type": "number", "exclusiveMinimum": 0,
                "description": "Check the total CHGCAR against XML NELECT and every fragment against its declared expected_electrons.",
            },
            "grid_profiles": {
                "type": "boolean",
                "description": "Include the exact planar charge difference profile in detailed sources.",
            },
            "charge_dipole": object_schema(
                {
                    "cut_density_max_e_per_angstrom3": {"type": "number", "minimum": 0},
                    "side_split_fraction": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1},
                },
                ["cut_density_max_e_per_angstrom3"],
            ),
            "paired_training": object_schema(
                {
                    "features": {"type": "array", "items": identity, "minItems": 1, "maxItems": 32, "uniqueItems": True},
                    "seed": {"type": "integer", "minimum": 0, "maximum": 4294967295},
                    "folds": {"type": "integer", "minimum": 2},
                    "leave_out_by": {"type": "string", "enum": ["material_id", "element"]},
                },
                ["features", "seed", "folds"],
            ),
            "paired_groups": {
                "type": "boolean",
                "description": "Group pairs by method, reference and available features. With detail=true return a CSV for each group.",
            },
            "observation_page": object_schema({
                "samples": {"type": "array", "minItems": 1, "uniqueItems": True, "items": identity},
                "features": {"type": "array", "minItems": 1, "uniqueItems": True, "items": identity},
                "offset": {"type": "integer", "minimum": 0},
                "limit": {"type": "integer", "minimum": 1, "maximum": 2000},
                "expected_manifest_sha256": {
                    "type": "string", "pattern": "^[a-fA-F0-9]{64}$",
                },
                "encoding": {"type": "string", "enum": ["csv", "json"]},
                "shard": object_schema({
                    "index": {"type": "integer", "minimum": 0},
                    "size": {"type": "integer", "minimum": 1, "maximum": 32},
                    "expected_layout_sha256": {"type": "string", "pattern": "^[a-fA-F0-9]{64}$"},
                }, ["index", "size"]),
            }),
            "cell_dos_normalization": {
                "type": "string", "enum": ["per_cell", "per_area"],
                "description": "Normalize paired total DOS state counts by the a-b area when set to per_area.",
            },
            "require_static_evidence": {
                "type": "boolean",
                "description": "Require verified inputs, static convergence and local artifact receipts for every sample.",
            },
            "local_potential": {
                "type": "boolean",
                "description": "Include trilinear mean LOCPOT minus XML Fermi at each projected site.",
            },
            "charge_tolerance_e": {
                "type": "number",
                "minimum": 0,
                "description": "Check Bader basin plus vacuum versus NELECT, and DDEC sum for neutral cells.",
            },
            "moment_threshold_mu_b": {
                "type": "number",
                "minimum": 0,
                "description": "Minimum absolute local moment to count as ordered in the collinear site pattern.",
            },
            "workers": {"type": "integer", "minimum": 1, "maximum": 4},
            "chunk_size": {
                "type": "integer",
                "minimum": 1,
                "maximum": 32,
                "description": "Upper bound on queued sample parses in each phase. Does not change matrix order.",
            },
            "incremental": {
                "type": "boolean",
                "description": "Reuse same-process local file checks by device, inode, size, mtime and ctime. Disable to rehash all inputs.",
            },
            "bond_window_ev": {
                "type": "array",
                "minItems": 2,
                "maxItems": 2,
                "items": {"type": "number"},
                "description": "Integrate both spin channels separately relative to LOBSTER Fermi.",
            },
            "integral_tolerance": {
                "type": "number",
                "minimum": 0,
                "description": "Absolute tolerance on cumulative and list comparisons in raw integrated units.",
            },
            "max_spilling_percent": {"type": "number", "minimum": 0},
            "detail": {"type": "boolean"},
            "files": {
                "type": "object",
                "description": "Sample ID to companion directory under workdir. Optional SHA256 by basename, Bader valences in atom order and LOBSTER bond label.",
                "additionalProperties": files,
            },
        },
        ["components", "files"],
    )


def tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            name="electronic_post_profile",
            description="Return electronic post-processing commands and their local availability.",
            input_schema=object_schema({}),
            handler=electronic_post_profile,
        ),
        ToolSpec(
            name="electronic_post_python_probe",
            description="Probe electronic post-processing Python libraries in main Python.",
            input_schema=object_schema(
                {"timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300}}
            ),
            handler=electronic_post_python_probe,
        ),
        ToolSpec(
            name="electronic_run_tool",
            description="Run bader, critic2, chargemol, lobster, Multiwfn, sumo, phonopy, ifermi, or BoltzTraP2 wrappers.",
            input_schema=object_schema(
                {
                    "tool_id": {"type": "string"},
                    "args": {"type": "array", "items": {"type": "string"}},
                    "stdin_text": {"type": "string"},
                    "mulliken_fragments": {
                        "type": "object",
                        "description": "Multiwfn spin populations by 1-based atom IDs",
                        "additionalProperties": {
                            "type": "array",
                            "minItems": 1,
                            "uniqueItems": True,
                            "items": {"type": "integer", "minimum": 1},
                        },
                    },
                    "workdir": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 600},
                    "expected_outputs": {"type": "array", "items": {"type": "string"}},
                },
                required=["tool_id"],
            ),
            handler=electronic_run_tool,
        ),
        ToolSpec(
            name="bader_run_and_parse",
            description="Run Bader on CHGCAR or parse existing ACF.dat. Optionally pass a hashed all-electron reference. VASP headers are checked for matching lattice, sites and FFT grid. Compare basin populations to POTCAR valence separately.",
            input_schema=object_schema(
                {
                    "workdir": {"type": "string"},
                    "parse_only": {"type": "boolean"},
                    "include_valence_deltas": {"type": "boolean"},
                    "reference_density": source_schema(),
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 600},
                },
                required=["workdir"],
            ),
            handler=bader_run_and_parse,
        ),
        ToolSpec(
            name="critic2_run_and_parse",
            description="Run critic2 or use parse_only observation for DDEC6, CHGCAR, AECCAR0/2, CHGDIFF, ELFCAR or LOCPOT. Supply Fermi level and a half-open fractional c vacuum window for work function.",
            input_schema=object_schema(
                {
                    "observation": object_schema(
                        {
                            "source": source_schema(),
                            "fermi_ev": {"type": "number"},
                            "component": {
                                "type": "string",
                                "enum": ["total", "spin_up", "spin_down", "diff", "diff_x", "diff_y", "diff_z"],
                            },
                            "components": {
                                "type": "array", "minItems": 1, "maxItems": 4, "uniqueItems": True,
                                "items": {
                                    "type": "string",
                                    "enum": ["total", "spin_up", "spin_down", "diff", "diff_x", "diff_y", "diff_z"],
                                },
                                "description": "Reduce several native components in one pass. Omit component, fermi_ev and vacuum_fraction.",
                            },
                            "axis": {"type": "string", "enum": ["a", "b", "c"]},
                            "slice_index_0based": {"type": "integer", "minimum": 0},
                            "persistent_cache": {"type": "boolean"},
                            "vacuum_fraction": {
                                "type": "array",
                                "items": {"type": "number"},
                                "minItems": 2,
                                "maxItems": 2,
                            },
                        },
                        ["source"],
                    ),
                    "workdir": {"type": "string"},
                    "parse_only": {"type": "boolean"},
                    "stdin_text": {"type": "string", "maxLength": 65536},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 600},
                },
                required=["workdir"],
            ),
            handler=critic2_run_and_parse,
        ),
        ToolSpec(
            name="ddec6_run_and_parse",
            description=(
                "Run local Chargemol from job_control.txt and a VASP density bundle or parse "
                "existing DDEC6 charges. Verify one-based atom order against POSCAR when present. "
                "Supply expected_charge_e and charge_tolerance_e to check net charge balance."
            ),
            input_schema=object_schema(
                {
                    "workdir": {"type": "string"},
                    "parse_only": {"type": "boolean", "default": True},
                    "expected_charge_e": {"type": "number"},
                    "charge_tolerance_e": {"type": "number", "exclusiveMinimum": 0},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 600},
                },
                ["workdir"],
            ),
            handler=ddec6_run_and_parse,
            annotations={"readOnlyHint": False, "destructiveHint": False},
        ),
        ToolSpec(
            name="lobster_run_and_parse",
            description="Run LOBSTER or read plain and gzip outputs for spilling, completion and selected curves.",
            input_schema=object_schema(
                {
                    "workdir": {"type": "string"},
                    "parse_only": {"type": "boolean"},
                    "coop_label": {"type": "string", "description": "COOPCAR.lobster curve label"},
                    "cohp_label": {
                        "type": "string",
                        "description": "Optional COHPCAR.lobster curve label, such as average or 1.",
                    },
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 600},
                },
                required=["workdir"],
            ),
            handler=lobster_run_and_parse,
        ),
        ToolSpec(
            name="phonopy_run_and_parse",
            description="Summarize existing Phonopy YAML frequency records. Choose frequency_file "
            "when several result files coexist. Non-parse mode also probes the executable.",
            input_schema=object_schema(
                {
                    "workdir": {"type": "string"},
                    "frequency_file": {"type": "string", "enum": list(FREQUENCY_FILES)},
                    "parse_only": {"type": "boolean"},
                    "timeout_seconds": {"type": "integer"},
                },
                required=["workdir"],
            ),
            handler=phonopy_run_and_parse,
        ),
        ToolSpec(
            name="sumo_band_dos_render",
            description=(
                "Use parse_only with analysis_batch for XML bands, spin, projections, input previews, optics, GW, BSE, static electric response or Wannier .eig. "
                "Use electronic_prepare_followup to prepare verified local inputs. "
                "Use parse_only with doscar to inspect native DOSCAR or DOSCAR.gz with declared projection columns. "
                "For DOS use dos_batch with one-based atoms, window_ev relative to each Fermi level and a positive near_fermi_ev radius. "
                "Set dataset.detail=true and provide evidence.structure per sample for verified CSV. "
                "Use dataset.observation_page to select observations in order and locate missing sources. "
                "For example, dataset.dos_windows=[{\"reference\":\"vacuum_upper\",\"window_ev\":[-6,-4]}] requires locpot, "
                "lower/upper fractional c windows, max_range_ev and surface orientation. "
                "Keep feature_matrix, dataset and adsorption_study together for ML. Check blockers and use dataset_subsets separately. "
                "Use dos_batch.persistent_cache for hash-bound cross-process reuse. Correct missing or mismatched files before retrying."
            ),
            input_schema=object_schema(
                {
                    "analysis_batch": analysis_schema(),
                    "dataset": dataset_schema(),
                    "dos_batch": dos_schema(),
                    "doscar": doscar_schema(),
                    "workdir": {"type": "string"},
                    "parse_only": {"type": "boolean"},
                    "timeout_seconds": {"type": "integer"},
                },
                required=["workdir"],
            ),
            handler=sumo_band_dos_render,
        ),
        ToolSpec(
            name="electronic_prepare_followup",
            description=(
                "Prepare local VASP SCF, mesh DOS or fixed-density band inputs from a converged XML. "
                "Supply next.directory and next.potcar, plus next.charge for bands. "
                "execute=false previews. execute=true writes and verifies inputs without submitting. "
                "Repeat an identical request to reuse intact files or complete an interrupted write."
            ),
            input_schema=object_schema(
                {
                    "workdir": {"type": "string"},
                    "analysis_batch": analysis_schema(),
                    "execute": {"type": "boolean", "default": False},
                },
                required=["workdir", "analysis_batch"],
            ),
            handler=electronic_prepare_followup,
            annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True},
        ),
        ToolSpec(
            name="pyprocar_band_dos_render",
            description=(
                "Plan pyprocar rendering or use parse_only observation to read native PROCAR bands "
                "by one-based atom, exact orbital header, and optional one-based k-point and band indices. "
                "compare_xml reports XML filling converted to the PROCAR convention for comparison only "
                "(factor two for scalar ISPIN=1, one for collinear spin channels and spinors)."
            ),
            input_schema=object_schema(
                {
                    "observation": object_schema(
                        {
                            "source": source_schema(),
                            "atom": {"type": "integer", "minimum": 1},
                            "orbital": {"type": "string"},
                            "fermi_ev": {"type": "number"},
                            "compare_xml": object_schema({
                                "source": source_schema(),
                                "scf": source_schema(),
                                "include_cartesian_magnetization": {
                                    "type": "boolean",
                                    "description": "Rotate XML spinor projections using its explicit SAXIS.",
                                },
                            }, ["source"]),
                            "spin": {"type": "string", "enum": ["up", "down", "unpolarized"]},
                            "noncollinear": {
                                "type": "boolean",
                                "description": "Read the three native signed spinor projections after each total table.",
                            },
                            "kpoints_1based": {
                                "type": "array", "minItems": 1, "uniqueItems": True,
                                "items": {"type": "integer", "minimum": 1},
                            },
                            "bands_1based": {
                                "type": "array", "minItems": 1, "uniqueItems": True,
                                "items": {"type": "integer", "minimum": 1},
                            },
                            "persistent_cache": {"type": "boolean"},
                        },
                        ["source", "atom", "orbital", "fermi_ev"],
                    ),
                    "workdir": {"type": "string"},
                    "parse_only": {"type": "boolean"},
                    "timeout_seconds": {"type": "integer"},
                },
                required=["workdir"],
            ),
            handler=pyprocar_band_dos_render,
        ),
        ToolSpec(
            name="wannier90_postprocess_check",
            description="Check Wannier90 spread and optionally validate formatted .eig, .amn and .mmn input completeness against .win.",
            input_schema=object_schema(
                {
                    "workdir": {"type": "string"},
                    "seed": {"type": "string", "pattern": "^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$"},
                    "check_inputs": {"type": "boolean"},
                },
                required=["workdir"],
            ),
            handler=wannier90_postprocess_check,
        ),
    ]


def electronic_post_profile(_arguments: JsonDict) -> JsonDict:
    commands = {
        "bader": local_command_path("bader"),
        "critic2": local_command_path("critic2"),
        "lobster": local_command_path("lobster"),
        "wannier90": local_command_path("wannier90.x"),
        "chargemol": local_command_path("chargemol"),
        "Multiwfn": local_command_path("Multiwfn"),
        "sumo-bandplot": environment_command(MAIN_SCRIPTS, "sumo-bandplot"),
        "phonopy": environment_command(MAIN_SCRIPTS, "phonopy"),
        "procar.py": str(PYPROCAR_SCRIPTS / "procar.py"),
        "wsl-ifermi": local_command_path("wsl-ifermi"),
        "wsl-boltztrap2": local_command_path("wsl-boltztrap2"),
    }
    return {
        "status": "ok",
        "python": MAIN_PYTHON,
        "pyprocar_python": PYPROCAR_PYTHON,
        "tools": {
            key: value for key, value in commands.items() if key not in {"wannier90", "chargemol"}
        },
        "available_commands": {key: shutil.which(value) for key, value in commands.items()},
    }


def electronic_post_python_probe(arguments: JsonDict) -> JsonDict:
    code = """
import importlib, json, sys
mods = {}
for name in sys.argv[1:]:
    try:
        mod = importlib.import_module(name)
        mods[name] = {"available": True, "version": getattr(mod, "__version__", "unknown")}
    except Exception as exc:
        mods[name] = {"available": False, "error": type(exc).__name__ + ": " + str(exc)}
print(json.dumps(mods, ensure_ascii=False))
"""
    main_result = run_process(
        command=[MAIN_PYTHON, "-c", code, "phonopy", "sumo", "pymatgen"],
        workdir=tempfile.gettempdir(),
        timeout_seconds=int(arguments.get("timeout_seconds") or 60),
        tool_id="electronic-python-probe-main",
        env_id="main-python",
        side_effect_level="P1_local_process",
        qualification_boundary="electronic post-processing import probe only",
    )
    pyprocar_result = run_process(
        command=[PYPROCAR_PYTHON, "-c", code, "pyprocar", "pyvista", "vtk", "numpy"],
        workdir=tempfile.gettempdir(),
        timeout_seconds=int(arguments.get("timeout_seconds") or 60),
        tool_id="electronic-python-probe-pyprocar",
        env_id="pyprocar",
        side_effect_level="P1_local_process",
        qualification_boundary="electronic post-processing import probe only",
    )
    if main_result["status"] == "completed":
        main_result["libraries"] = json.loads(main_result["stdout"])
    if pyprocar_result["status"] == "completed":
        pyprocar_result["libraries"] = json.loads(pyprocar_result["stdout"])
    status = (
        "completed"
        if main_result["status"] == "completed" and pyprocar_result["status"] == "completed"
        else "failed"
    )
    return {
        "status": status,
        "main_python": main_result,
        "pyprocar_python": pyprocar_result,
        "libraries": {
            **main_result.get("libraries", {}),
            **pyprocar_result.get("libraries", {}),
        },
    }


def electronic_run_tool(arguments: JsonDict) -> JsonDict:
    tool_id = str(arguments["tool_id"])
    if tool_id == "chargemol":
        if arguments.get("args") or arguments.get("stdin_text"):
            raise ValueError("chargemol_reads_job_control_from_workdir")
        return run_process(
            command=[local_command_path("chargemol")],
            workdir=arguments.get("workdir"),
            timeout_seconds=int(arguments.get("timeout_seconds") or 120),
            expected_outputs=["DDEC6_even_tempered_net_atomic_charges.xyz"],
            tool_id=tool_id,
            env_id="electronic-post",
            side_effect_level="P2_local_science_tool",
            qualification_boundary="DDEC6 process receipt only",
        )
    allowed = {
        "bader": local_command_path("bader"),
        "critic2": local_command_path("critic2"),
        "lobster": local_command_path("lobster"),
        "Multiwfn": local_command_path("Multiwfn"),
        "multiwfn": local_command_path("Multiwfn"),
        "sumo-bandplot": environment_command(MAIN_SCRIPTS, "sumo-bandplot"),
        "phonopy": environment_command(MAIN_SCRIPTS, "phonopy"),
        "procar.py": str(PYPROCAR_SCRIPTS / "procar.py"),
        "wsl-ifermi": local_command_path("wsl-ifermi"),
        "wsl-boltztrap2": local_command_path("wsl-boltztrap2"),
    }
    key = tool_id if tool_id in allowed else tool_id.lower()
    if key not in allowed:
        raise ValueError(f"unsupported electronic post-processing tool: {tool_id}")
    args = [str(arg) for arg in arguments.get("args") or []]
    command = [allowed[key], *args]
    env_id = "electronic-post"
    if key == "procar.py":
        command = [PYPROCAR_PYTHON, allowed[key], *args]
        env_id = "pyprocar"
    result = run_process(
        command=command,
        workdir=arguments.get("workdir"),
        timeout_seconds=int(arguments.get("timeout_seconds") or 120),
        expected_outputs=[str(path) for path in arguments.get("expected_outputs") or []],
        tool_id=tool_id,
        env_id=env_id,
        side_effect_level="P2_local_science_tool",
        stdin_text=arguments.get("stdin_text"),
        qualification_boundary="electronic post-processing command result only",
    )
    if key.lower() == "multiwfn" and "mulliken_fragments" in arguments:
        result["spin_population"] = {"status": "insufficient_evidence"}
        if result.get("status") == "completed" and arguments.get("stdin_text", "").split()[:3] == ["7", "5", "1"]:
            stdout = result.get("stdout", "")
            # Large basis listings push the startup banner out of the transport tail.
            # Require a count from the actual FCHK, never from the last printed row.
            if args and not re.search(r"Atoms:\s*\d+", stdout):
                source = Path(arguments["workdir"]) / args[0]
                if source.suffix.lower() in {".fch", ".fchk"} and source.is_file():
                    with source.open("rb") as stream:
                        count = re.search(rb"(?m)^Number of atoms\s+I\s+(\d+)\s*$", stream.read(4096))
                    if count:
                        stdout = f"Atoms: {int(count[1])}\n" + stdout
            result["spin_population"] = mulliken_spin(stdout, arguments["mulliken_fragments"])
    return result


def mulliken_spin(stdout: str, fragments: JsonDict) -> JsonDict:
    """Parse only the integrated atom table, never the shell or orbital populations."""
    header = re.split(r"Atom\s+Alpha pop\.\s+Beta pop\.\s+Spin pop\.\s+Atomic charge", stdout)
    count = re.search(r"Atoms:\s*(\d+)", stdout)
    insufficient = {"status": "insufficient_evidence"}
    if len(header) != 2 or not count:
        return insufficient
    table, _, tail = header[1].partition("Total net charge:")
    total = re.search(r"Total spin electrons:\s*([-+\d.]+)", tail)
    rows = re.findall(
        r"(?m)^\s*(\d+)\(([A-Za-z]+) *\)\s+[-+\d.]+\s+[-+\d.]+\s+([-+\d.]+)\s+[-+\d.]+\s*$",
        table,
    )
    if not total or [int(row[0]) for row in rows] != list(range(1, int(count[1]) + 1)):
        return insufficient
    spins = {int(i): float(value) for i, _, value in rows}
    # Multiwfn prints five decimals for individual populations and eight for the total.
    if abs(math.fsum(spins.values()) - float(total[1])) > len(rows) * 0.000005 + 0.000000005:
        return insufficient
    if any(not ids or len(set(ids)) != len(ids) or not set(ids) <= spins.keys() for ids in fragments.values()):
        return {"status": "invalid_fragment"}
    return {
        "status": "parsed", "method": "Mulliken alpha minus beta (electrons)",
        "total": float(total[1]), "atoms": [
            {"index": int(i), "element": element, "spin": spins[int(i)]} for i, element, _ in rows
        ],
        "fragments": {key: math.fsum(spins[i] for i in ids) for key, ids in fragments.items()},
        "scientific_qualification": "not_evaluated",
    }


def native_postprocess(arguments, workdir, tool_id, args, outputs):
    from chem_compute_vasp.electronic_descriptors import file_stamp

    def stamp(path):
        try:
            return file_stamp(path) if path.is_file() and not path.is_symlink() else None
        except FileNotFoundError:
            return None

    paths = [workdir / name for name in outputs]
    if any(p.is_symlink() for p in paths):
        raise ValueError("native_output_symlink")
    existing = {p: stamp(p) for p in paths}
    result = electronic_run_tool(
        {
            "tool_id": tool_id,
            "args": args,
            "workdir": str(workdir),
            "timeout_seconds": int(arguments.get("timeout_seconds") or 120),
            "expected_outputs": outputs,
            "stdin_text": arguments.get("stdin_text"),
        }
    )
    fresh = set()
    if result["status"] == "completed":
        for path in paths:
            if (current := stamp(path)) is not None and current != existing[path]:
                fresh.add(path.name)
    return result, fresh


def native_missing(result, workdir, reason="fresh_output_missing"):
    return {
        "status": "missing_output" if result["status"] == "completed" else "failed",
        "reason": reason if result["status"] == "completed" else "native_process_failed",
        "scientifically_qualified": False,
        "workdir": str(workdir),
        "run_result": result,
        "summary": {"exists": False},
    }


def bader_run_and_parse(arguments: JsonDict) -> JsonDict:
    workdir = Path(str(arguments["workdir"])).resolve()
    run_result = None
    reference_evidence = {}
    if not bool(arguments.get("parse_only")):
        from chem_compute_vasp.electronic_descriptors import file_stamp, unchanged, verified_file
        from chem_compute_vasp.electronic_field import bader_reference_alignment

        command_args = ["CHGCAR"]
        sources = []
        if "reference_density" in arguments:
            ref = arguments["reference_density"]
            path, stamp = verified_file(workdir, ref, 512_000_000, incremental=True)
            primary = workdir / "CHGCAR"
            try:
                sources = [(primary, file_stamp(primary)), (path, stamp)]
                alignment = bader_reference_alignment(primary, path)
                unchanged(sources)
            except (ValueError, OSError, ImportError, IndexError) as exc:
                return {
                    "status": "BLOCK", "reason": str(exc), "run_result": None,
                    "scientifically_qualified": False, "workdir": str(workdir),
                    "blockers": ["bader_reference_alignment_unverified"],
                }
            command_args += ["-ref", str(path)]
            reference_evidence = {
                "reference_density": {**ref, "same_run_verified": False, "alignment": alignment},
            }
        run_result, fresh = native_postprocess(
            arguments, workdir, "bader", command_args, ["ACF.dat"]
        )
        if sources:
            unchanged(sources)
        if "ACF.dat" not in fresh:
            return native_missing(run_result, workdir)
    summary = parse_bader_acf(workdir / "ACF.dat")
    summary.update(reference_evidence)
    balance = summary.get("electron_balance_status")
    if balance == "inconsistent" or (run_result and balance != "consistent"):
        return {
            "status": "partial",
            "workdir": str(workdir),
            "run_result": run_result,
            "scientifically_qualified": False,
            "reason": "acf_electron_balance_unverified",
            "summary": summary,
        }
    if arguments.get("include_valence_deltas") is True:
        try:
            summary["valence_deltas"] = bader_valence_deltas(workdir, summary)
        except (ImportError, OSError, ValueError) as exc:
            summary["valence_deltas"] = {"status": "unavailable", "reason": str(exc)}
    return {
        "status": "missing_output"
        if not summary["exists"]
        else "partial"
        if not summary["atom_count"]
        or summary.get("valence_deltas", {}).get("status") == "unavailable"
        else "ok",
        "scientifically_qualified": False,
        "workdir": str(workdir),
        "run_result": run_result,
        "summary": summary,
    }


def critic2_run_and_parse(arguments: JsonDict) -> JsonDict:
    workdir = Path(str(arguments["workdir"])).resolve()
    if "observation" in arguments:
        return local_observation(arguments, workdir, bands=False)
    run_result = None
    outputs = ["critic2.out", "critic2.log", "stdout.txt"]
    if not bool(arguments.get("parse_only")):
        run_result, fresh = native_postprocess(arguments, workdir, "critic2", [], outputs)
        outputs = [name for name in outputs if name in fresh]
        if outputs:
            summary = parse_critic2_output(workdir / outputs[0])
        elif (
            run_result["status"] == "completed"
            and arguments.get("stdin_text")
            and run_result.get("stdout")
        ):
            summary = critic2_summary(run_result["stdout"])
            summary.update(exists=True, path=None, source="captured_stdout_tail")
        else:
            return native_missing(run_result, workdir)
    else:
        summary = parse_critic2_output(first_existing(workdir, outputs))
    return {
        "status": "ok" if summary["exists"] else "missing_output",
        "workdir": str(workdir),
        "run_result": run_result,
        "summary": summary,
    }


def ddec6_run_and_parse(arguments: JsonDict) -> JsonDict:
    from chem_compute_vasp.electronic_descriptors import (
        digest_at,
        field_observation,
        file_stamp,
        unchanged,
    )
    from pymatgen.io.vasp.inputs import Poscar

    from servers.electronic_dataset import match_positions

    workdir = Path(arguments["workdir"]).resolve()
    filename = "DDEC6_even_tempered_net_atomic_charges.xyz"
    path = workdir / filename
    result = {"workdir": str(workdir), "run_result": None, "scientifically_qualified": False}
    expected = arguments.get("expected_charge_e")
    tolerance = arguments.get("charge_tolerance_e")
    if (expected is None) != (tolerance is None) or (
        expected is not None and (not math.isfinite(expected) or not math.isfinite(tolerance) or tolerance <= 0)
    ):
        return {**result, "status": "blocked", "reason": "supply_finite_expected_charge_and_positive_tolerance"}
    if arguments.get("parse_only", True) is False:
        required = ["job_control.txt", "CHGCAR", "AECCAR2", "POTCAR", "POSCAR"]
        missing = [
            name for name in required
            if (workdir / name).is_symlink() or not (workdir / name).is_file()
            or not (workdir / name).stat().st_size
        ]
        if missing:
            return {**result, "status": "blocked", "reason": "ddec6_input_missing", "missing": missing}
        result["run_result"], fresh = native_postprocess(arguments, workdir, "chargemol", [], [filename])
        if filename not in fresh:
            return native_missing(result["run_result"], workdir)
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= 8_000_000:
        return {**result, "status": "missing_output", "reason": "local_ddec6_xyz_required"}
    try:
        stamp = file_stamp(path)
        summary = field_observation(path, {})
        summary["source_sha256"] = digest_at(path, stamp)
        summary["geometry_status"] = "unknown"
        poscar = workdir / "POSCAR"
        if poscar.exists():
            if poscar.is_symlink() or not poscar.is_file() or not 0 < poscar.stat().st_size <= 8_000_000:
                raise ValueError("local_poscar_required")
            pos_stamp = file_stamp(poscar)
            geometry = Poscar.from_file(poscar, check_for_potcar=False).structure
            if [site.specie.symbol for site in geometry] != [atom["symbol"] for atom in summary["atoms"]]:
                raise ValueError("ddec_species_or_order_mismatch")
            match_positions(
                {"lattice_angstrom": geometry.lattice.matrix, "fractional": geometry.frac_coords},
                [atom["xyz_angstrom"] for atom in summary["atoms"]],
            )
            summary.update(geometry_status="matched", poscar_sha256=digest_at(poscar, pos_stamp))
            unchanged([(poscar, pos_stamp)])
        unchanged([(path, stamp)])
        residual = None if expected is None else summary["total_net_charge_e"] - expected
        summary.update(
            expected_charge_e=expected, charge_residual_e=residual, charge_tolerance_e=tolerance,
            charge_balance_status=(
                "unknown" if residual is None else "consistent" if abs(residual) <= tolerance else "inconsistent"
            ),
        )
        return {**result, "status": "partial" if summary["charge_balance_status"] == "inconsistent" else "ok", "summary": summary}
    except (IndexError, OSError, ValueError) as exc:
        return {**result, "status": "partial", "reason": str(exc)[:140]}


def lobster_run_and_parse(arguments: JsonDict) -> JsonDict:
    workdir = Path(str(arguments["workdir"])).resolve()
    run_result = None
    fresh = None
    if not bool(arguments.get("parse_only")):
        run_result, fresh = native_postprocess(
            arguments,
            workdir,
            "lobster",
            [],
            [
                "lobsterout",
                "COHPCAR.lobster",
                "ICOHPLIST.lobster",
                "COOPCAR.lobster",
                "ICOOPLIST.lobster",
            ],
        )
        if "lobsterout" not in fresh:
            return native_missing(run_result, workdir)
    log_path = workdir / (lobster_filename(workdir, "lobsterout") if fresh is None else "lobsterout")
    try:
        summary = parse_lobster_output(log_path)
    except (OSError, ValueError) as exc:
        summary = {"exists": True, "path": str(log_path), "finished": False, "reason": str(exc)}
    for kind in ("cohp", "coop"):
        label = arguments.get(kind + "_label")
        if not label:
            continue
        try:
            kind_name = kind.upper()
            if fresh is not None and not {f"{kind_name}CAR.lobster", f"I{kind_name}LIST.lobster"} <= fresh:
                raise ValueError("fresh_lobster_curve_or_integral_missing")
            population = read_lobster_population(workdir, kind, allow_gzip=fresh is None)
            summary[kind] = spectrum = parse_lobster_cohp(workdir, label, kind, population=population)
            issues = []
            spilling = summary.get("spilling_by_occurrence_percent")
            if spilling and len(spilling) != (2 if spectrum["spin_polarized"] else 1):
                issues.append("lobster_spilling_spin_count_mismatch")
            if kind in summary.get("skipped_populations", []):
                issues.append("lobster_log_skipped_curve_output")
            if any("list_issue" in channel for channel in spectrum["channels"].values()):
                issues.append("nonfinite_bond_list_integral")
            if issues:
                spectrum["quality_issues"] = issues
        except (
            ImportError,
            OSError,
            ValueError,
            KeyError,
            IndexError,
            RuntimeError,
            TypeError,
        ) as exc:
            summary[kind] = {"status": "unavailable", "reason": str(exc)}
    partial = not summary["finished"] or any(
        summary.get(k, {}).get("status") == "unavailable" or summary.get(k, {}).get("quality_issues")
        for k in ("cohp", "coop")
    )
    return {
        "status": "missing_output" if not summary["exists"] else "partial" if partial else "ok",
        "scientifically_qualified": False,
        "workdir": str(workdir),
        "run_result": run_result,
        "summary": summary,
    }


def phonopy_run_and_parse(arguments: JsonDict) -> JsonDict:
    workdir = Path(str(arguments["workdir"])).resolve()
    run_result = None
    if not bool(arguments.get("parse_only")):
        run_result = electronic_run_tool(
            {
                "tool_id": "phonopy",
                # The Phonopy 2.48 command has no --version option.
                "args": ["--help"],
                "workdir": str(workdir),
                "timeout_seconds": int(arguments.get("timeout_seconds") or 120),
            }
        )
    # Phonopy normally writes configuration to phonopy.yaml. Retain support
    # for legacy frequency records there only if no result file was found.
    selected = arguments.get("frequency_file")
    candidates = [name for name in FREQUENCY_FILES[:-1] if (workdir / name).is_file()]
    common = {"workdir": str(workdir), "run_result": run_result, "scientifically_qualified": False}
    if selected is None and len(candidates) > 1:
        return {**common, "status": "ambiguous_frequency_source", "candidates": candidates}
    if selected is None:
        selected = candidates[0] if candidates else "phonopy.yaml"
    if selected not in FREQUENCY_FILES:
        raise ValueError("invalid_frequency_file")
    summary = parse_phonopy_summary(workdir / selected)
    if not summary["exists"]:
        status = "missing_output"
    elif summary["invalid_records"]:
        status = "invalid_frequencies"
    elif not summary["frequency_count"]:
        status = "missing_frequencies"
    elif run_result is not None and run_result["status"] != "completed":
        status = "partial"
    else:
        status = "ok"
    return {
        **common,
        "status": status,
        "summary": summary,
    }


def _checked_followup_geometry(
    root: Path, request: JsonDict, files: JsonDict,
) -> VerifiedFile:
    """Bind a selected native structure without replacing the evaluated frame by guesswork."""
    import numpy as np
    from chem_compute_ops.project_authorization import assert_no_reparse_path
    from chem_compute_vasp.electronic_descriptors import unchanged, verified_file
    from chem_compute_vasp.periodic_sampling import periodic_flags
    from pymatgen.io.vasp.inputs import Poscar

    from servers.structure_poscar import _parse_poscar_bytes, strip_poscar_velocity_block

    source = request["structure"]
    lexical = root / source["path"]
    if lexical.name not in {"CONTCAR", "POSCAR"} or lexical.is_symlink():
        raise ValueError("selected_native_structure_required")
    assert_no_reparse_path(root, lexical)
    path, stamp = verified_file(root, source, 8_000_000)
    raw = path.read_bytes()
    unchanged([(path, stamp)])
    planned = strip_poscar_velocity_block(raw)
    _parse_poscar_bytes(planned)  # Reject unsupported tails, not just malformed coordinates.
    text = planned.decode("utf-8")
    expected = Poscar.from_str(files["POSCAR"])
    selected = Poscar.from_str(text)
    a, b = expected.structure, selected.structure
    if a.species != b.species or not np.allclose(a.lattice.matrix, b.lattice.matrix, atol=1e-6, rtol=0):
        raise ValueError("selected_structure_cell_or_species_mismatch")
    delta = a.frac_coords - b.frac_coords
    flags = periodic_flags(request.get("periodic_boundary_flags"))
    if flags is not None:
        delta -= np.rint(delta) * flags
    if not np.all(np.linalg.norm(delta @ a.lattice.matrix, axis=1) <= 1e-5):
        raise ValueError("selected_structure_coordinates_mismatch")
    if expected.selective_dynamics is not None and (
        selected.selective_dynamics is None
        or not np.array_equal(expected.selective_dynamics, selected.selective_dynamics)
    ):
        raise ValueError("selected_structure_constraints_mismatch")
    files["POSCAR"] = text
    return path, stamp


def prepare_followup(root, record, *, handoff=False, write=False):
    import numpy as np
    from chem_compute_vasp.band_path import read_line_path
    from chem_compute_vasp.calculation_analysis import incar_values
    from chem_compute_vasp.electronic_descriptors import unchanged, verified_file
    from pymatgen.io.vasp.inputs import Incar, Poscar
    from pymatgen.io.vasp.outputs import Chgcar

    from servers.vasp_input_compiler import vasp_input_bundle_compile

    request = record["next"]
    preview = record["preview"]
    dest = root / request["directory"]
    blockers = list(preview["blockers"])
    result = {
        "blockers": blockers,
        "written": False,
        "compiler_status": "not_called",
        "tool": "vasp_input_bundle_compile",
    }
    if (
        dest.is_symlink()
        or dest.resolve() == root
        or ".." in dest.parts
        or not dest.resolve().is_relative_to(root)
        or (dest.exists() and (not handoff or not dest.is_dir()))
    ):
        blockers.append("destination_exists" if dest.exists() else "invalid_destination")
    if blockers:
        return result
    files = preview["inputs"]
    params = preview["parent_parameters"]
    incar = Incar.from_str(files["INCAR"])
    if handoff and "ENCUT" not in incar:
        blockers.append("parent_cutoff_missing")
    selected = _checked_followup_geometry(root, request, files) if "structure" in request else None
    checkpoint = None
    band = request["target"] == "bands"
    if band:
        if "charge" not in request:
            blockers.append("matching_chgcar_missing")
            return result
        ref = request["charge"]
        checkpoint = verified_file(root, ref, 512_000_000)
        charge = Chgcar.from_file(str(checkpoint[0]))
        unchanged([checkpoint])
        a = Poscar.from_str(files["POSCAR"]).structure
        b = charge.structure
        if (
            a.species != b.species
            or not np.allclose(a.lattice.matrix, b.lattice.matrix, atol=1e-6, rtol=0)
            or any(
                a.lattice.get_distance_and_image(x, y)[0] > 1e-5
                for x, y in zip(a.frac_coords, b.frac_coords, strict=True)
            )
        ):
            blockers.append("charge_geometry_mismatch")
        grids = 4 if params["LSORBIT"] or params["LNONCOLLINEAR"] else params["ISPIN"]
        if len(charge.data) != grids or not all(np.isfinite(v).all() for v in charge.data.values()):
            blockers.append("charge_spin_grid_mismatch")
        if (
            params["NELECT"] is None
            or abs(float(charge.data["total"].mean()) - params["NELECT"]) > 1e-3
        ):
            blockers.append("charge_electron_mismatch")
        if params["LDAU"] and (params["LMAXMIX"] or 0) < 4:
            blockers.append("charge_lmaxmix_insufficient")
        del charge  # Release the real-space grids before staging checkpoint bytes.
        result["charge"] = {**ref, "same_run_verified": False}
        if blockers:
            return result
    args = dict(
        workdir=str(dest),
        task_family={"bands": "band", "dos": "dos", "scf": "static"}[request["target"]],
        poscar_content=files["POSCAR"],
        prefer_vaspkit=False,
        write=False,
        defer_potcar=True,
        incar_overrides=incar_values(files["INCAR"]),
    )
    if selected is not None:
        args.pop("poscar_content")
        args.update(poscar_path=str(selected[0]), expected_structure_sha256=request["structure"]["source_sha256"].lower())
    if "periodic_boundary_flags" in request:
        args["periodic_boundary_flags"] = request["periodic_boundary_flags"]
    if band:
        path_info, errors = read_line_path(files["KPOINTS"], request.get("periodic_boundary_flags"))
        if errors or path_info.get("coordinate_system") != "reciprocal":
            blockers.extend(errors or ["reciprocal_line_mode_pairs_required"])
            return result
        args.update(
            kpoints_strategy="line",
            points_per_segment=path_info["points_per_segment"],
            line_path=path_info["line_path"],
        )
    else:
        grid = preview["kpoints"]
        args.update(
            kpoints_strategy=grid["centering"].lower(), kpoints=grid["mesh"],
            shift=grid["shift"], expected_kpoints=grid,
        )
    compiled = vasp_input_bundle_compile(args)
    result.update(
        arguments=args,
        compiler_status=compiled["status"],
        deferred=["POTCAR"] + (["CHGCAR"] if band else []),
    )
    blockers.extend(compiled.get("blockers", []))
    if compiled["status"] == "preview":
        from pymatgen.io.vasp.inputs import Kpoints

        generated = compiled["files"]
        if selected is not None:
            identity = compiled["structure_identity"]
            if identity["planned_sha256"] != hashlib.sha256(files["POSCAR"].encode()).hexdigest():
                blockers.append("compiled_structure_mismatch")
            result["structure_identity"] = {**identity, "matches_xml_geometry": True, "same_run_verified": False}
        actual = Incar.from_str(generated["INCAR"]["content"])
        result["parameter_differences"] = [k for k in incar if str(actual.get(k)) != str(incar[k])]
        if result["parameter_differences"]:
            blockers.append("compiled_incar_mismatch")
        expected = Kpoints.from_str(files["KPOINTS"])
        try:
            observed = Kpoints.from_str(generated["KPOINTS"]["content"])
            same = (
                expected.style == observed.style
                and expected.num_kpts == observed.num_kpts
                and (band or np.array_equal(expected.kpts_shift, observed.kpts_shift))
                and len(expected.kpts) == len(observed.kpts)
                and np.allclose(expected.kpts, observed.kpts, atol=1e-12, rtol=0)
            )
        except (ValueError, TypeError, IndexError):
            same = False
        if not same:
            blockers.append("compiled_kpoints_mismatch_use_preview_kpoints")
        result["kpoints_verified"] = bool(same)
        if handoff and not blockers:
            result.update(publish_followup(
                root, dest, record, compiled, result, checkpoint=checkpoint, selected=selected, write=write,
            ))
    return result


def publish_followup(root, dest, record, compiled, preparation, *, checkpoint, selected, write):
    from chem_compute_ops.project_authorization import assert_no_reparse_path
    from chem_compute_ops.project_layout import directory_path
    from chem_compute_vasp.electronic_descriptors import unchanged, verified_file
    from chem_compute_vasp.input_validation import parse_potcar_metadata_bytes

    from servers.vasp_input_compiler import _publish_vasp_compiled_inputs

    request = record["next"]
    if "potcar" not in request:
        return {"blockers": ["matching_potcar_required"]}
    assert_no_reparse_path(root, dest)
    parent = verified_file(root, record, 512_000_000, incremental=True)
    potcar, stamp = verified_file(root, request["potcar"], 32_000_000)
    potcar_raw = potcar.read_bytes()
    metadata = parse_potcar_metadata_bytes(potcar_raw)
    mapping = metadata.get("potential_mapping") or []
    titles = [str(metadata["potential_family"]) + " " + m["potential"] for m in mapping]
    observed = [" ".join(title.split()[:2]) for title in record["preview"]["potcar_titles"]]
    if not observed or titles != observed or metadata["dataset_end_count"] != len(observed):
        return {"blockers": ["potcar_title_or_dataset_mismatch"]}
    if metadata["sha256"] != "sha256:" + request["potcar"]["source_sha256"].lower():
        return {"blockers": ["source_hash_mismatch"]}
    inputs = {
        "POSCAR": record["preview"]["inputs"]["POSCAR"].encode(),
        "INCAR": compiled["files"]["INCAR"]["content"].encode(),
        "KPOINTS": compiled["files"]["KPOINTS"]["content"].encode(),
    }
    hashes = {name: hashlib.sha256(raw).hexdigest() for name, raw in inputs.items()}
    inputs["POTCAR"] = potcar_raw
    hashes["POTCAR"] = request["potcar"]["source_sha256"].lower()
    stamps = [parent, (potcar, stamp)]
    if selected is not None:
        stamps.append(selected)
    if checkpoint is not None:
        # The parser checked this exact revision. Preview only needs its digest;
        # for publication, verify the bytes to be written before releasing them.
        hashes["CHGCAR"] = request["charge"]["source_sha256"].lower()
        stamps.append(checkpoint)
        if write:
            unchanged(stamps)
            inputs["CHGCAR"] = checkpoint[0].read_bytes()
            if hashlib.sha256(inputs["CHGCAR"]).hexdigest() != hashes["CHGCAR"]:
                return {"blockers": ["source_hash_mismatch"]}
    unchanged(stamps)
    # Any existing output indicates the directory has been used since preparation.
    if dest.is_dir() and any(
        p.name not in hashes and not re.fullmatch(r"\.chem-publish-[a-z0-9_]{8}\.tmp", p.name)
        for p in dest.iterdir()
    ):
        return {"blockers": ["destination_contains_other_files"]}
    publication = None
    if write:
        try:
            publication = _publish_vasp_compiled_inputs(dest, inputs)
        except FileExistsError:
            return {"blockers": ["destination_input_conflict"]}
    project_prepare = None
    project_blockers = []
    try:
        directory_path(root, dest, role="03_计算", existing_bundle=True)
        if len(dest.relative_to(root).parts) < 2:
            raise ValueError("local_bundle_dir_layout_directory_role_invalid")
        project_prepare = {
            "engine": "vasp", "backend": "local", "execute": False,
            "task_family": preparation["arguments"]["task_family"], "source_directory": str(dest),
        }
        if "CHGCAR" in hashes:
            project_prepare["input_paths"] = [str(dest / "CHGCAR")]
            project_prepare["scientific_spec"] = {"vasp_parent_artifacts": {"CHGCAR": hashes["CHGCAR"]}}
        if (selected is not None and selected[0].name == "CONTCAR"
                and hashes["POSCAR"] == request["structure"]["source_sha256"].lower()):
            project_prepare.setdefault("scientific_spec", {})["vasp_parent_geometry"] = {
                "sha256": hashes["POSCAR"], "bytes": len(inputs["POSCAR"]),
            }
    except ValueError as exc:
        project_blockers.append(str(exc))
    return {
        "written": bool(publication and publication["written_files"]),
        "publication": publication,
        "deferred": [],
        "input_sha256": hashes,
        "expected_artifacts": record["preview"]["expected_artifacts"],
        "potcar_identity": "declared_sha256_and_xml_titles_checked",
        "additional_project_inputs": ["CHGCAR"] if "CHGCAR" in hashes else [],
        "project_prepare": project_prepare,
        "project_prepare_blockers": project_blockers,
    }


def electronic_prepare_followup(arguments: JsonDict) -> JsonDict:
    return sumo_band_dos_render(
        {**arguments, "parse_only": not arguments.get("execute")},
        handoff=True,
        prepare_inputs=arguments.get("execute") is True,
    )


def sumo_band_dos_render(arguments: JsonDict, *, handoff=False, prepare_inputs=False) -> JsonDict:
    workdir = Path(str(arguments["workdir"])).resolve()
    cache = None
    if prepare_inputs and (arguments.get("parse_only") or "analysis_batch" not in arguments):
        return {"status": "blocked", "reason": "prepare_inputs_requires_exclusive_analysis"}
    if (arguments.get("parse_only") or prepare_inputs) and any(
        arguments.get(k, {}).get("persistent_cache") for k in ("analysis_batch", "dos_batch", "doscar")
    ):
        from servers.electronic_cache import ElectronicCache

        try:
            cache = ElectronicCache()
        except (OSError, ValueError) as exc:
            return {"status": "blocked", "reason": str(exc)}
    if "doscar" in arguments:
        from chem_compute_vasp.electronic_descriptors import doscar_observation

        if not arguments.get("parse_only") or {"analysis_batch", "dataset", "dos_batch"} & arguments.keys():
            return {"status": "blocked", "reason": "exclusive_parse_only_required"}
        return doscar_observation(workdir, arguments["doscar"], cache=cache)
    if "analysis_batch" in arguments:
        from chem_compute_vasp.electronic_bands import batch

        if not (arguments.get("parse_only") or prepare_inputs) or "dataset" in arguments or "dos_batch" in arguments:
            return {"status": "blocked", "reason": "exclusive_parse_only_required"}
        try:
            options = arguments["analysis_batch"]
            if handoff:
                options = {**options, "incremental": True}
            response = batch(workdir, options, cache=cache)
            for record in response["records"]:
                if "directory" in record.get("next", {}):
                    try:
                        record["preparation"] = prepare_followup(
                            workdir, record, handoff=handoff, write=prepare_inputs
                        )
                    except Exception as exc:
                        record["preparation"] = {"blockers": [str(exc)[:140]], "written": False}
                    if record["preparation"]["blockers"]:
                        response["status"] = "partial"
                elif handoff or "structure" in record.get("next", {}):
                    response["status"] = "partial"
                    record["preparation"] = {"blockers": ["followup_directory_required"], "written": False}
                    response["status"] = "partial"
            if handoff:
                ready = sum(not record["preparation"]["blockers"] for record in response["records"])
                response["status"] = (
                    "blocked" if not ready
                    else "partial" if response["errors"] or ready < len(response["records"])
                    else "ok"
                )
                response["ready_inputs"] = ready
                response["files_written"] = any(
                    record["preparation"]["written"] for record in response["records"]
                )
            return response
        except ValueError as exc:
            return {"status": "blocked", "reason": str(exc)}
    if "dataset" in arguments and "dos_batch" not in arguments:
        return {"status": "blocked", "reason": "dos_batch_required"}
    if "dos_batch" in arguments:
        from chem_compute_vasp.electronic_descriptors import dos_batch

        if not arguments.get("parse_only"):
            return {"status": "blocked", "reason": "parse_only_required"}
        try:
            batch_options = arguments["dos_batch"]
            config = arguments.get("dataset")
            shard = (config or {}).get("observation_page", {}).get("shard")
            layout = manifest_stamp = None
            if "sample_manifest" in batch_options:
                if shard is None or "samples" in batch_options:
                    raise ValueError("sample_manifest_requires_observation_shard")
                from servers.electronic_dataset import read_shard_manifest

                samples, layout, manifest_stamp = read_shard_manifest(
                    workdir, batch_options["sample_manifest"], shard, dos_schema()["properties"]["samples"],
                )
                batch_options = dict(batch_options, samples=samples)
            if "samples" not in batch_options:
                raise ValueError("dos_samples_required")
            if len(batch_options["samples"]) > 32 and shard is None:
                raise ValueError("batch_requires_observation_shard")
            if "dataset" in arguments:
                from servers.electronic_dataset import material_dataset, observation_shard

                if shard is not None:
                    return observation_shard(
                        workdir, batch_options, config, shard, cache=cache,
                        layout=layout, manifest_stamp=manifest_stamp,
                    )
                return material_dataset(
                    workdir, batch_options, config, cache=cache,
                )
            result = dos_batch(workdir, batch_options, cache=cache)
            if cache:
                result["disk_hits"] = cache.hits
            return result
        except ValueError as exc:
            return {"status": "blocked", "reason": str(exc)}
    run_result = None
    if not bool(arguments.get("parse_only")):
        run_result = electronic_run_tool(
            {
                "tool_id": "sumo-bandplot",
                "args": ["--help"],
                "workdir": str(workdir),
                "timeout_seconds": int(arguments.get("timeout_seconds") or 120),
            }
        )
    artifacts = [
        name
        for name in ["vasprun.xml", "EIGENVAL", "DOSCAR", "band.dat", "dos.dat"]
        if (workdir / name).exists()
    ]
    return {
        "status": "ok" if artifacts else "missing_input",
        "workdir": str(workdir),
        "run_result": run_result,
        "artifacts": artifacts,
        "render_plan": ["sumo-bandplot", "sumo-dosplot"],
    }


def local_observation(arguments, workdir, *, bands):
    from chem_compute_vasp.electronic_descriptors import observation

    if not arguments.get("parse_only"):
        return {"status": "blocked", "reason": "parse_only_required"}
    options = arguments["observation"]
    cache = None
    if options.get("persistent_cache"):
        from servers.electronic_cache import ElectronicCache

        try:
            cache = ElectronicCache()
        except (OSError, ValueError) as exc:
            return {"status": "blocked", "reason": str(exc)}
    return observation(workdir, options, bands=bands, cache=cache)


def pyprocar_band_dos_render(arguments: JsonDict) -> JsonDict:
    workdir = Path(str(arguments["workdir"])).resolve()
    if "observation" in arguments:
        return local_observation(arguments, workdir, bands=True)
    run_result = None
    if not bool(arguments.get("parse_only")):
        run_result = electronic_run_tool(
            {
                "tool_id": "procar.py",
                "args": ["--help"],
                "workdir": str(workdir),
                "timeout_seconds": int(arguments.get("timeout_seconds") or 120),
            }
        )
    summary = parse_procar_summary(workdir / "PROCAR")
    return {
        "status": "ok" if summary["exists"] else "missing_input",
        "workdir": str(workdir),
        "run_result": run_result,
        "summary": summary,
        "render_plan": ["pyprocar bandsplot", "pyprocar dosplot"],
    }


def wannier90_postprocess_check(arguments: JsonDict) -> JsonDict:
    from chem_compute_vasp.electronic_descriptors import digest_at, file_stamp, unchanged
    from chem_compute_vasp.electronic_spectra import wannier_inputs

    workdir = Path(str(arguments["workdir"])).resolve()
    seed = arguments.get("seed", "wannier90")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}", seed):
        raise ValueError("invalid_wannier_seed")
    win = workdir / f"{seed}.win"
    wout = workdir / f"{seed}.wout"
    summary = parse_wannier_summary(win, wout)
    missing = [p.name for p in (win, wout) if not p.exists()]
    result = {
        "status": "ok" if not missing else "missing_input",
        "workdir": str(workdir),
        "missing": missing,
        "summary": summary,
    }
    if arguments.get("check_inputs"):
        files = {"win": win, **{ext: workdir / f"{seed}.{ext}" for ext in ("eig", "amn", "mmn")}}
        try:
            stamps = {}
            for ext, path in files.items():
                if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= 256_000_000:
                    raise ValueError(f"missing_or_unusable_wannier_{ext}")
                stamps[ext] = file_stamp(path)
            # Read the dimensions again within the same verified snapshot.
            settings = parse_wannier_summary(win, None)
            observed = wannier_inputs(files, settings["num_wann"], settings["num_bands"])
            digests = {files[ext].name: digest_at(files[ext], stamp) for ext, stamp in stamps.items()}
            unchanged((files[ext], stamp) for ext, stamp in stamps.items())
            result["inputs"] = {
                "status": "validated", **observed, "source_sha256": digests,
                "same_run_verified": False,
            }
            result["status"] = "ok"
        except (ValueError, OSError) as exc:
            result["status"] = "partial"
            result["inputs"] = {"status": "unavailable", "reason": str(exc)}
    return result


def first_existing(workdir: Path, names: list[str]) -> Path:
    for name in names:
        path = workdir / name
        if path.exists():
            return path
    return workdir / names[0]


_ACF_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?")


def _acf_number(token: str) -> float:
    if not _ACF_NUMBER.fullmatch(token):
        raise ValueError("invalid_acf_number")
    normalized = token.upper().replace("D", "E")
    value = float(normalized)
    if not math.isfinite(value) or (value == 0 and re.search("[1-9]", normalized.partition("E")[0])):
        raise ValueError("nonfinite_acf_number")
    return value


def parse_bader_acf(path: Path) -> JsonDict:
    if not path.exists():
        return {"exists": False, "path": str(path), "atom_count": 0, "total_charge": None}
    charges: list[float] = []
    xyz: list[list[float]] = []
    symbols: list[str | None] = []
    standard_columns = False
    raw = path.read_bytes()
    totals: dict[str, float] = {}
    source = {"exists": True, "path": str(path), "source_sha256": hashlib.sha256(raw).hexdigest()}
    for line in raw.decode("utf-8", errors="replace").splitlines():
        if re.search(r"\bX\s+Y\s+Z\s+CHARGE\s+MIN\s+DIST\s+ATOMIC\s+VOL\b", line, re.I):
            standard_columns = True
            continue
        label, _, token = line.partition(":")
        key = label.strip().upper()
        if key in {"VACUUM CHARGE", "NUMBER OF ELECTRONS"}:
            try:
                value = _acf_number(token.strip())
            except ValueError:
                return {**source, "atom_count": 0, "reason": "invalid_acf_summary"}
            if totals.setdefault(key, value) != value:
                return {**source, "atom_count": 0, "reason": "invalid_acf_summary"}
            continue
        fields = line.split()
        if not fields or not fields[0].isdigit():
            if standard_columns and len(fields) >= 5 and not line.lstrip().startswith("#"):
                return {**source, "atom_count": 0, "reason": "invalid_acf_row"}
            continue
        # ACF is positional. Never let an unreadable population move the
        # following minimum distance or atomic volume into the charge column.
        symbol = None
        if len(fields) > 1 and fields[1].isalpha():
            from ase.data import atomic_numbers

            if atomic_numbers.get(fields[1]):
                symbol = fields.pop(1)
        try:
            # The Henkelman header promises XYZ, population, distance and volume.
            # A blank column otherwise shifts a perfectly finite distance into charge.
            if standard_columns and len(fields) != 7:
                raise ValueError("invalid_acf_columns")
            if len(fields) < 5 or int(fields[0]) != len(charges) + 1:
                raise ValueError("invalid_acf_index")
            values = [_acf_number(item) for item in fields[1:]]
        except ValueError:
            return {**source, "atom_count": 0, "reason": "invalid_acf_row"}
        charges.append(values[3])
        xyz.append(values[:3])
        symbols.append(symbol)
    vacuum = totals.get("VACUUM CHARGE")
    total_e = totals.get("NUMBER OF ELECTRONS")
    try:
        population = math.fsum(charges)
        residual = (
            None if total_e is None or vacuum is None or not charges
            else math.fsum((population, vacuum, -total_e))
        )
    except OverflowError:
        return {**source, "atom_count": 0, "reason": "invalid_acf_summary"}
    tolerance = max(1e-4, (len(charges) + 2) * 5e-6)
    return {
        **source,
        "vacuum_e": vacuum,
        "reported_total_e": total_e,
        "electron_balance_residual_e": residual,
        "electron_balance_status": (
            "unknown" if residual is None else "consistent" if abs(residual) <= tolerance
            else "inconsistent"
        ),
        "basin_electrons": charges,
        "xyz_angstrom": xyz,
        "elements": symbols,
        "atom_count": len(charges),
        "charges": charges,
        "total_charge": population if charges else None,
    }


def bader_valence_deltas(workdir: Path, summary: JsonDict) -> JsonDict:
    """Compare Bader populations to the matching PAW valence populations."""
    from pymatgen.io.vasp.inputs import Poscar, Potcar

    from servers.electronic_dataset import match_positions

    poscar = Poscar.from_file(workdir / "POSCAR", check_for_potcar=False)
    potentials = Potcar.from_file(workdir / "POTCAR")
    charges = summary.get("charges") or []
    if (
        not charges
        or len(charges) != len(poscar.structure)
        or poscar.site_symbols != [potential.element for potential in potentials]
    ):
        raise ValueError("bader_poscar_potcar_atom_order_or_count_mismatch")
    structure = poscar.structure
    for symbol, site in zip(summary["elements"], structure, strict=True):
        if symbol is not None and symbol != site.specie.symbol:
            raise ValueError("bader_poscar_element_mismatch")
    check_order: Callable[[dict[str, object], list[list[float]]], None] = match_positions
    check_order(
        {"lattice_angstrom": structure.lattice.matrix, "fractional": structure.frac_coords},
        summary["xyz_angstrom"],
    )
    reference = [
        float(potential.nelectrons)
        for count, potential in zip(poscar.natoms, potentials, strict=True)
        for _ in range(count)
    ]
    return {
        "status": "ok",
        "convention": "bader_population_minus_paw_valence",
        "index_base": 1,
        "atoms": [
            {
                "atom_index": i,
                "bader_e": charge,
                "zval_e": zval,
                "delta_e": charge - zval,
                "net_charge_e": zval - charge,
                "electron_gain_e": charge - zval,
            }
            for i, (charge, zval) in enumerate(zip(charges, reference, strict=True), 1)
        ],
    }


def parse_critic2_output(path: Path) -> JsonDict:
    if not path.exists():
        return {"exists": False, "path": str(path), "critical_point_count": 0}
    return {
        "exists": True,
        "path": str(path),
        **critic2_summary(path.read_text(encoding="utf-8", errors="replace")),
    }


def critic2_summary(text: str) -> JsonDict:
    point_lines = [
        line
        for line in text.splitlines()
        if re.search(r"^\s*(?:BCP|RCP|CCP|NACP|CP)\b", line, flags=re.I)
    ]
    return {
        "critical_point_count": len(point_lines),
        "rho_values": [
            float(match.group(1))
            for match in re.finditer(
                r"\brho\s+([+-]?(?:\d+\.\d+|\d+)(?:[Ee][+-]?\d+)?)", text, flags=re.I
            )
        ],
    }


MAX_LOBSTER_BYTES = 32_000_000


def lobster_filename(directory: Path, name: str) -> str:
    plain = directory / name
    packed = directory / (name + ".gz")
    return packed.name if not (plain.exists() or plain.is_symlink()) and packed.is_file() else name


def lobster_stamp(path: Path, reason: str):
    from chem_compute_vasp.electronic_descriptors import file_stamp

    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= MAX_LOBSTER_BYTES:
        raise ValueError(reason)
    return file_stamp(path)


@contextmanager
def lobster_stream(path: Path):
    opener = gzip.open if path.suffix == ".gz" else Path.open
    try:
        with opener(path, "rb") as stream:
            yield stream
    except (gzip.BadGzipFile, EOFError, zlib.error) as exc:
        raise ValueError(f"compressed_lobster_corrupt_or_truncated:{path.name}") from exc


def materialize_lobster(path: Path, temporary: Path) -> Path:
    output = temporary / path.stem
    expanded = 0
    with lobster_stream(path) as source, output.open("wb") as target:
        while block := source.read(1024 * 1024):
            expanded += len(block)
            if expanded > MAX_LOBSTER_BYTES:
                raise ValueError(f"expanded_lobster_byte_limit:{path.name}")
            target.write(block)
    return output


def parse_lobster_output(path: Path) -> JsonDict:
    from chem_compute_vasp.electronic_descriptors import digest_at, unchanged

    if not path.exists() and not path.is_symlink():
        return {"exists": False, "path": str(path), "finished": False}
    stamp = lobster_stamp(path, "bounded_lobsterout_required_under_workdir")
    with lobster_stream(path) as stream:
        content = stream.read(MAX_LOBSTER_BYTES + 1)
    if len(content) > MAX_LOBSTER_BYTES:
        raise ValueError(f"expanded_lobster_byte_limit:{path.name}")
    digest = digest_at(path, stamp) if path.suffix == ".gz" else hashlib.sha256(content).hexdigest()
    unchanged([(path, stamp)])
    text = content.decode("utf-8", errors="replace")
    spelling = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)\s*%"
    total = [float(v) for v in re.findall(r"\btotal[ \t]+spilling:\s*" + spelling, text, re.I)]
    charge = [float(v) for v in re.findall(r"\bcharge[ \t]+spilling:\s*" + spelling, text, re.I)]
    basis = {}
    _, marker, block = text.partition("setting up local basis functions...")
    if marker:
        for line in block.lstrip().splitlines():
            entry = re.fullmatch(r"\s*([A-Z][a-z]?)\s+\(([^()]+)\)\s+(.+?)\s*", line)
            if entry is None:
                break
            symbol, name, orbitals = entry.groups()
            if symbol in basis:
                raise ValueError("duplicate_lobster_basis_element")
            basis[symbol] = {"type": name, "orbitals": sorted(orbitals.split())}
    return {
        "exists": True,
        "path": str(path),
        "finished": bool(
            re.search(r"^\s*(?:LOBSTER\s+)?finished\b(?!\s+with errors)", text, re.I | re.M)
        ),
        "spilling_by_occurrence_percent": total,
        "charge_spilling_by_occurrence_percent": charge,
        "source_sha256": digest,
        "total_spilling_percent": total[0] if total else None,
        "reported_basis": basis,
        "skipped_populations": sorted({
            family.lower()
            for family in re.findall(r"^\s*SKIPPING writing (COHP|COOP)CAR\.lobster\b", text, re.I | re.M)
        }),
    }


def read_lobster_population(workdir: Path, kind, *, allow_gzip=True, filenames=None):
    from chem_compute_vasp.electronic_descriptors import digest_at, unchanged

    kind_name = kind.upper()
    names = (f"{kind_name}CAR.lobster", f"I{kind_name}LIST.lobster")
    if filenames is None:
        filenames = [lobster_filename(workdir, name) if allow_gzip else name for name in names]
    path, companion = (workdir / name for name in filenames)
    stamps = [(path, lobster_stamp(path, "bounded_cohpcar_required_under_workdir"))]
    if companion.exists() or companion.is_symlink():
        stamps.append((companion, lobster_stamp(companion, "bounded_icohplist_required_under_workdir")))

    with ExitStack() as stack:
        files = [source for source, _ in stamps]
        if any(source.suffix == ".gz" for source in files):
            temporary = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="chem-lobster-")))
            files = [
                materialize_lobster(source, temporary) if source.suffix == ".gz" else source
                for source in files
            ]
        parsed = _parse_lobster_population(files[0], files[1] if len(files) == 2 else None, kind)
        digests = [digest_at(source, stamp) for source, stamp in stamps]
        unchanged(stamps)
    source, energies, listed, entries, curve_endpoints, orbital_conflicts = parsed
    list_digest = digests[1] if len(digests) == 2 else None
    return path, source, energies, listed, entries, list_digest, digests[0], curve_endpoints, orbital_conflicts


def _parse_lobster_population(path: Path, companion: Path | None, kind):
    from collections import defaultdict

    from pymatgen.io.lobster import Cohpcar, Icohplist

    with path.open() as stream:
        title = stream.readline()
        family = re.search(r"\bp?(COHP|COOP|COBI)\s+file\s+generated\s+by\s+LOBSTER\b", title, re.I)
        if family and family[1].lower() != kind:
            raise ValueError("lobster_population_kind_mismatch")
        parameters = stream.readline().split()
        try:
            curves, spins, points = map(int, parameters[:3])
        except ValueError as exc:
            raise ValueError("invalid_lobster_curve_header") from exc
        if (
            len(parameters) < 6
            or not 1 <= curves <= MAX_LOBSTER_BYTES // 4
            or spins not in (1, 2)
            or not 1 <= points <= 10_000
            or not stream.readline()
        ):
            raise ValueError("invalid_lobster_curve_header")
        headers = list(islice(stream, curves - 1))
        if len(headers) != curves - 1 or len(stream.readline().split()) != 1 + 2 * curves * spins:
            raise ValueError("invalid_lobster_curve_columns")
    source = Cohpcar(filename=str(path), are_coops=kind == "coop")
    if not math.isfinite(source.efermi):
        raise ValueError("invalid_lobster_fermi")
    orbital_count = sum("[" in h for h in headers)
    if orbital_count != sum(len(v) for v in (source.orb_res_cohp or {}).values()):
        raise ValueError("duplicate_or_unsupported_orbital_projection")
    curve_endpoints = {}
    orbital_conflicts = set()
    n = 0
    atom_pair = re.compile(r":\s*([A-Z][a-z]?\d+)(?:\[[^]]+\])?\s*->\s*([A-Z][a-z]?\d+)(?:\[[^]]+\])?\s*\(")
    for header in headers:
        match = atom_pair.search(header)
        if "[" not in header:
            n += 1
            if match:
                curve_endpoints[str(n)] = match.groups()
        elif n and str(n) in curve_endpoints and (not match or match.groups() != curve_endpoints[str(n)]):
            orbital_conflicts.add(str(n))
    energies = source.energies.tolist()
    if len(energies) != points:
        raise ValueError("lobster_curve_point_count_mismatch")
    if not all(map(math.isfinite, energies)):
        raise ValueError("cohp_energy_grid_invalid")
    listed = None
    entries = defaultdict(list)
    if companion is not None:
        listed = Icohplist(filename=str(companion), are_coops=kind == "coop").icohplist
        with companion.open() as stream:
            for line in stream:
                fields = line.split()
                if len(fields) > 1 and "_" not in fields[1]:
                    entries[fields[0]].append(fields)
    return source, energies, listed, entries, curve_endpoints, orbital_conflicts


def parse_lobster_cohp(workdir: Path, label: str, kind="cohp", *, population=None) -> JsonDict:
    path, source, energies, listed, by_label, list_digest, curve_digest, curve_endpoints, orbital_conflicts = (
        population if population is not None else read_lobster_population(workdir, kind)
    )
    if label not in source.cohp_data or source.cohp_data[label].get("COHP") is None:
        raise ValueError("bond_not_projected")
    if label in orbital_conflicts:
        raise ValueError("orbital_bond_header_endpoint_mismatch")
    bond = source.cohp_data[label]
    data = bond["COHP"]
    sites = [int(i) + 1 for i in bond.get("sites", [])]
    record = None
    if sites and listed is not None:
        if label not in listed:
            raise ValueError("bond_list_missing")
        entry = listed[label]
        entries = by_label[label]
        if not entries or len(entries) != (
            2 if source.is_spin_polarized and len(entries[0]) != 9 else 1
        ):
            raise ValueError("ambiguous_periodic_bond")
        fields = entries[0]
        if len(entries) > 1 and entries[1][1:7] != fields[1:7]:
            raise ValueError("spin_image_mismatch")
        if (
            [int(re.search(r"\d+$", a)[0]) for a in fields[1:3]] != sites
            or abs(entry["length"] - bond["length"]) > 0.001
            or set(data) != set(entry["icohp"])
        ):
            raise ValueError("bond_list_mismatch")
        if label in curve_endpoints and tuple(fields[1:3]) != curve_endpoints[label]:
            raise ValueError("curve_list_bond_species_mismatch")
        record = {
            "endpoints": fields[1:3],
            "translation": list(entry["translation"]) if len(fields) >= 8 else None,
            "multiplicity": 1 if len(fields) >= 8 else int(fields[5]),
            "source_sha256": list_digest,
            "same_run_verified": False,
        }
    channels = {}
    for spin, values in data.items():
        minus_cohp = (-values if kind == "cohp" else values).tolist()
        integrated = bond["ICOHP"][spin].tolist()
        if len(integrated) != len(energies) or not all(map(math.isfinite, integrated)):
            raise ValueError("integrated_curve_invalid")
        if len(minus_cohp) != len(energies) or not all(map(math.isfinite, minus_cohp)):
            raise ValueError("cohp_curve_invalid")
        listed = entry["icohp"][spin] if record else None
        channel = {
            "integrated_raw": integrated,
            "raw": values.tolist(),
            "list_value_raw": listed,
            "bonding": [max(0.0, value) for value in minus_cohp],
            "antibonding": [min(0.0, value) for value in minus_cohp],
        }
        if listed is not None and not math.isfinite(listed):
            channel.update(list_value_raw=None, list_issue="nonfinite_bond_list_integral")
        channels["up" if int(spin) == 1 else "down"] = channel
    return {
        "status": "parsed",
        "source": str(path),
        "label": label,
        "energy_ev": energies,
        "energy_reference": "as_stored",
        "fermi_ev": float(source.efermi),
        "orbital_pairs": sorted((source.orb_res_cohp or {}).get(label, {})),
        "curve_endpoints": list(curve_endpoints[label]) if label in curve_endpoints else None,
        "convention": "minus_cohp" if kind == "cohp" else "coop",
        "channels": channels,
        "sites_1based": sites,
        "length_angstrom": bond.get("length"),
        "list_record": record,
        "spin_polarized": source.is_spin_polarized,
        "source_sha256": curve_digest,
    }


def parse_phonopy_summary(path: Path) -> JsonDict:
    if not path.is_file():
        return {"exists": False, "path": str(path), "frequency_count": 0, "imaginary_mode_count": None}
    # Stream Phonopy's block YAML (mesh.py and band_structure.py). Do not
    # interpret comments, unit names or the numeric prefix of a broken line.
    field = re.compile(rb"^\s*(?:-\s+)?frequency\s*:\s*(.*)", re.I)
    number = re.compile(rb"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?")
    digest = hashlib.sha256()
    count = invalid = negative = 0
    minimum = math.inf
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            match = field.match(line)
            if match is None:
                continue
            token = match[1].partition(b"#")[0].strip()
            if not number.fullmatch(token) or not math.isfinite(value := float(token)):
                invalid += 1
                continue
            count += 1
            negative += value < 0
            minimum = min(minimum, value)
    return {
        "exists": True,
        "path": str(path),
        "source_sha256": digest.hexdigest(),
        "frequency_count": count,
        "invalid_records": invalid,
        "imaginary_mode_count": negative if count and not invalid else None,
        "min_frequency": minimum if count and not invalid else None,
    }


def parse_procar_summary(path: Path) -> JsonDict:
    if not path.exists():
        return {"exists": False, "path": str(path)}
    text = path.read_text(encoding="utf-8", errors="replace")
    header = re.search(
        r"#\s*of\s*k-points:\s*(\d+).*?#\s*of\s*bands:\s*(\d+).*?#\s*of\s*ions:\s*(\d+)",
        text,
        flags=re.I | re.S,
    )
    return {
        "exists": True,
        "path": str(path),
        "kpoint_count": int(header.group(1)) if header else None,
        "band_count": int(header.group(2)) if header else None,
        "ion_count": int(header.group(3)) if header else None,
    }


def parse_wannier_summary(win: Path, wout: Path | None) -> JsonDict:
    num_wann = None
    num_bands = None
    if win.exists():
        if win.is_symlink() or not win.is_file() or win.stat().st_size > 2_000_000:
            raise ValueError("unusable_wannier_win")
        text = win.read_text(encoding="utf-8", errors="replace")
        for key in ("num_wann", "num_bands"):
            vals = re.findall(rf"(?im)^\s*{key}\s*(?:=|:)\s*(\d+)\s*(?:[!#].*)?$", text)
            if len(set(vals)) > 1:
                raise ValueError("conflicting_wannier_dimensions")
            if key == "num_wann" and vals:
                num_wann = int(vals[0])
            elif vals:
                num_bands = int(vals[0])
    total_spread = None
    if wout is not None and wout.exists():
        if wout.is_symlink() or not wout.is_file() or wout.stat().st_size > 16_000_000:
            raise ValueError("unusable_wannier_wout")
        text = wout.read_text(encoding="utf-8", errors="replace")
        values = re.findall(
            r"(?im)^\s*(?:Total spread|Omega Total|Total Spread \(Ang\^2\))\s*[:=]?\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?)\s*$",
            text,
        )
        if values:
            total_spread = float(values[-1].upper().replace("D", "E"))
    return {
        "num_wann": num_wann,
        "num_bands": num_bands,
        "total_spread": total_spread,
        "win_exists": win.exists(),
        "wout_exists": wout is not None and wout.exists(),
    }
