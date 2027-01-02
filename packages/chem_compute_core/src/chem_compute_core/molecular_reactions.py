"""Project-local molecular ensembles with source-bound IRC and thermochemistry."""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
from collections import Counter
from collections.abc import Callable
from copy import deepcopy
from typing import TYPE_CHECKING, Any, NotRequired, TypedDict

import numpy as np
from scipy.constants import Avogadro, Boltzmann, R, atm, bar
from scipy.special import logsumexp

from .molecular_analysis import finite, identity, mode_identity
from .molecular_candidates import _symmetry_alignment
from .molecular_fragments import Energy, analyze_fragments
from .molecular_irc import (
    _rmsd,
    assess_paths,
    check_initial_direction,
    check_isotopes,
    check_minimum_modes,
    check_model,
    check_spin,
    mode_recovery,
    verify_thermal_source,
)
from .molecular_thermochemistry import (
    EH,
    classical_rotor,
    entropy_floor,
    relative_exchange,
    reservoir_exchange,
)

KJ = EH * Avogadro / 1000
ERRORS = (ValueError, TypeError, KeyError, IndexError, OSError, OverflowError)


if TYPE_CHECKING:
    from rdkit.Chem.rdchem import Mol


class _Coordination(TypedDict):
    metal: str
    formal_charge: int
    position_angstrom: str | list[float]
    donor_idx0: NotRequired[list[int]]


class _Assembly(TypedDict, total=False):
    frames: list[int]
    reaction_smarts: str
    coordination: _Coordination
    max_matches: int


class _Product(TypedDict):
    candidate_id: str
    frame: int
    canonical_smiles: str
    component_indices: list[list[int]]
    output_to_source: list[list[int] | None]
    equivalent_mappings: list[list[list[int] | None]]
    formal_charge: int
    atom_count: int
    bond_count: int
    unassigned_stereo_count: int
    metal_index: NotRequired[int]
    donor_idx0: NotRequired[list[int]]


def _graph_smiles(mol: Mol) -> str:
    from rdkit import Chem

    copy = Chem.Mol(mol)
    for atom in copy.GetAtoms():
        atom.SetAtomMapNum(0)
    Chem.AssignStereochemistry(copy, cleanIt=True, force=True)
    return str(Chem.MolToSmiles(copy, isomericSmiles=True))


def _metal_complex(ligand: Mol, options: _Coordination) -> tuple[Mol, list[list[int] | None]]:
    from pymatgen.core.periodic_table import Element
    from rdkit import Chem

    from .project_structure_io import sd_identity

    donors = options.get("donor_idx0", sd_identity(ligand)["donor_idx0"])
    if (
        not donors
        or any(type(i) is not int or not 0 <= i < ligand.GetNumAtoms() for i in donors)
        or len(set(donors)) != len(donors)
    ):
        raise ValueError("explicit_unique_donor_indices_required")
    if not Element(options["metal"]).is_metal or type(options["formal_charge"]) is not int:
        raise ValueError("explicit_metal_and_formal_charge_required")
    metal = Chem.Atom(options["metal"])
    metal.SetFormalCharge(options["formal_charge"])
    metal.SetNoImplicit(True)
    if not ligand.GetConformer().Is3D():
        raise ValueError("three_dimensional_ligand_required")
    positions = ligand.GetConformer().GetPositions()
    center = options["position_angstrom"]
    point = (
        positions[donors].mean(axis=0)
        if center == "donor_centroid"
        else np.asarray(center, dtype=float)
    )
    if (
        point.shape != (3,)
        or not np.isfinite(point).all()
        or np.min(np.linalg.norm(positions - point, axis=1)) < 1e-6
    ):
        raise ValueError("invalid_or_coincident_metal_position")
    mol = Chem.RWMol(ligand)
    # No state, label or energy of a free ligand qualifies the new complex.
    for key in mol.GetPropNames(includePrivate=True):
        mol.ClearProp(key)
    target = mol.AddAtom(metal)
    mol.GetConformer().SetAtomPosition(target, point.tolist())
    for idx in donors:
        mol.AddBond(idx, target, Chem.BondType.DATIVE)
    Chem.SanitizeMol(mol)
    # Match RDKit's 3D CTAB reader, including square-planar stereochemistry.
    Chem.AssignStereochemistryFrom3D(mol, replaceExistingTags=False)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    if Chem.GetFormalCharge(mol) != Chem.GetFormalCharge(ligand) + metal.GetFormalCharge():
        raise ValueError("coordination_charge_changed")
    mol.SetProp("donor_idx0", ",".join(map(str, donors)))
    origins: list[list[int] | None] = [[0, i] for i in range(target)]
    origins.append(None)
    return mol.GetMol(), origins


def _mapped_product(
    products: tuple[Mol, ...], parents: list[Mol]
) -> tuple[Mol, list[list[int] | None]]:
    from rdkit import Chem
    from rdkit.Chem import rdDepictor

    origins: list[list[int] | None] = []
    expected = {(j, a.GetIdx()): a for j, parent in enumerate(parents) for a in parent.GetAtoms()}
    for part in products:
        for a in part.GetAtoms():
            if not a.HasProp("react_idx") or not a.HasProp("react_atom_idx"):
                raise ValueError("reaction_mapping_not_conserved")
            pair = (a.GetIntProp("react_idx"), a.GetIntProp("react_atom_idx"))
            src = expected.pop(pair, None)
            if src is None:
                raise ValueError("reaction_mapping_not_conserved")
            if (src.GetAtomicNum(), src.GetIsotope()) != (a.GetAtomicNum(), a.GetIsotope()):
                raise ValueError("reaction_element_or_isotope_changed")
            a.SetAtomMapNum(src.GetAtomMapNum())
            origins.append(list(pair))
        part.RemoveAllConformers()
        Chem.SanitizeMol(part)
    if expected:
        raise ValueError("reaction_mapping_not_conserved")
    combined = products[0]
    for part in products[1:]:
        combined = Chem.CombineMols(combined, part)
    Chem.SanitizeMol(combined)
    if Chem.GetFormalCharge(combined) != sum(Chem.GetFormalCharge(m) for m in parents):
        raise ValueError("reaction_charge_changed")
    if Chem.AddHs(combined).GetNumAtoms() != sum(Chem.AddHs(m).GetNumAtoms() for m in parents):
        raise ValueError("reaction_hydrogen_balance_changed")
    Chem.AssignStereochemistry(combined, cleanIt=True, force=True)
    rdDepictor.Compute2DCoords(combined)
    return combined, origins


def _reaction_products(
    parents: list[Mol], smarts: str, limit: int
) -> tuple[list[tuple[Mol, list[list[int] | None]]], list[dict[str, object]], bool]:
    from rdkit.Chem import rdChemReactions

    reaction = rdChemReactions.ReactionFromSmarts(smarts)
    if reaction is not None and reaction.GetNumAgentTemplates():
        raise ValueError("unmapped_reaction_agents_not_supported")
    if (
        reaction is None
        or reaction.GetNumReactantTemplates() != len(parents)
        or reaction.GetNumProductTemplates() == 0
    ):
        raise ValueError("reaction_template_fragment_count_mismatch")
    maps = []
    for side in (reaction.GetReactants(), reaction.GetProducts()):
        labels = [a.GetAtomMapNum() for part in side for a in part.GetAtoms()]
        if 0 in labels or len(set(labels)) != len(labels):
            raise ValueError("reaction_mapping_not_conserved")
        maps.append(set(labels))
    if maps[0] != maps[1]:
        raise ValueError("reaction_mapping_not_conserved")
    matches = reaction.RunReactants(tuple(parents), maxProducts=limit + 1)
    if not matches:
        raise ValueError("reaction_template_no_match")
    accepted = []
    rejected: list[dict[str, object]] = []
    for i, match in enumerate(matches[:limit]):
        try:
            accepted.append(_mapped_product(match, parents))
        except (ValueError, RuntimeError) as exc:
            rejected.append({"match_index": i, "reason": str(exc)})
    if not accepted:
        raise ValueError(rejected[0]["reason"])
    return accepted, rejected, len(matches) <= limit


def assemble_sd_records(contents: list[bytes], options: _Assembly) -> tuple[str, dict[str, object]]:
    """Enumerate graph candidates only. Return one verified SD record per distinct graph."""
    from rdkit import Chem

    from .project_structure_io import read_sd_record, sd_identity

    frames: list[int] | list[None] = (
        options["frames"] if "frames" in options else [None] * len(contents)
    )
    if not contents or len(frames) != len(contents):
        raise ValueError("one_frame_per_fragment_required")
    parents, sources = [], []
    for content, frame in zip(contents, frames, strict=True):
        mol, block, index, _ = read_sd_record(content, frame)
        sd_identity(mol)
        parents.append(mol)
        sources.append(
            {
                "frame": index,
                "record_sha256": hashlib.sha256(block).hexdigest(),
                "source_sha256": hashlib.sha256(content).hexdigest(),
            }
        )
    coordination = "coordination" in options
    if coordination == ("reaction_smarts" in options):
        raise ValueError("select_one_assembly_mode")
    if coordination:
        if "max_matches" in options:
            raise ValueError("match_limit_requires_reaction_template")
        if len(parents) != 1:
            raise ValueError("one_ligand_record_required")
        matches = [_metal_complex(parents[0], options["coordination"])]
        rejected: list[dict[str, object]] = []
        complete = True
    else:
        limit = options.get("max_matches", 64)
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError("invalid_match_limit")
        matches, rejected, complete = _reaction_products(parents, options["reaction_smarts"], limit)
    candidates: dict[str, _Product] = {}
    representatives: dict[str, Mol] = {}
    buffer = io.StringIO()
    with Chem.SDWriter(buffer) as writer:
        # V2000 has only three columns for each CTAB atom map number.
        writer.SetForceV3000(
            coordination or any(a.GetAtomMapNum() > 999 for m in parents for a in m.GetAtoms())
        )
        for mol, origins in matches:
            smiles = _graph_smiles(mol)
            graph_id = identity(["isomeric_graph_v1", smiles])
            if graph_id in candidates:
                # The same graph can be produced in a different atom order.
                permutation = mol.GetSubstructMatch(representatives[graph_id], useChirality=True)
                if len(permutation) != len(origins):
                    raise ValueError("equivalent_product_mapping_unavailable")
                candidates[graph_id]["equivalent_mappings"].append(
                    [origins[i] for i in permutation]
                )
                continue
            representatives[graph_id] = mol
            row: _Product = dict(
                candidate_id=graph_id,
                frame=len(candidates),
                canonical_smiles=smiles,
                component_indices=[list(indices) for indices in Chem.GetMolFrags(mol)],
                unassigned_stereo_count=sum(
                    str(s.specified) == "Unspecified" for s in Chem.FindPotentialStereo(mol)
                ),
                output_to_source=origins,
                equivalent_mappings=[],
                formal_charge=Chem.GetFormalCharge(mol),
                atom_count=mol.GetNumAtoms(),
                bond_count=mol.GetNumBonds(),
            )
            if coordination:
                row["metal_index"] = mol.GetNumAtoms() - 1
                row["donor_idx0"] = sd_identity(mol)["donor_idx0"]
            candidates[graph_id] = row
            mol.SetProp("candidate_id", graph_id)
            mol.SetProp("output_to_source", json.dumps(origins))
            mol.SetProp("source_records", json.dumps(sources))
            writer.write(mol)
    text = buffer.getvalue()
    supplier = Chem.ForwardSDMolSupplier(io.BytesIO(text.encode()), removeHs=False)
    for check, row in zip(supplier, candidates.values(), strict=True):
        expected = representatives[row["candidate_id"]]
        if (
            check is None
            or _graph_smiles(check) != row["canonical_smiles"]
            or json.loads(check.GetProp("output_to_source")) != row["output_to_source"]
            or not np.allclose(
                check.GetConformer().GetPositions(),
                expected.GetConformer().GetPositions(),
                atol=6e-5,
                rtol=0,
            )
            or [a.GetAtomicNum() for a in check.GetAtoms()]
            != [a.GetAtomicNum() for a in expected.GetAtoms()]
            or [a.GetAtomMapNum() for a in check.GetAtoms()]
            != [a.GetAtomMapNum() for a in expected.GetAtoms()]
            or check.GetNumAtoms() != row["atom_count"]
            or check.GetNumBonds() != row["bond_count"]
        ):
            raise ValueError("assembly_readback_mismatch")
    warnings = []
    if rejected:
        warnings.append("some_reaction_matches_rejected")
    if not complete:
        warnings.append("reaction_match_limit_reached")
    if any(candidate["unassigned_stereo_count"] for candidate in candidates.values()):
        warnings.append("unassigned_product_stereochemistry")
    return text, dict(
        warnings=warnings,
        candidates=list(candidates.values()),
        source_records=sources,
        matches_examined=len(matches) + len(rejected),
        rejected_matches=rejected,
        enumeration_complete=complete,
        geometry="unrelaxed_3d" if coordination else "depiction_2d",
    )


def check_thermal_reference(p: dict[str, Any], temperature: float, source_pressure: float) -> None:
    if not finite(temperature) or not finite(source_pressure):
        raise ValueError("temperature_or_reference_pressure_mismatch")
    # A concentration reference requires an equivalent ideal-gas pressure in the source.
    pressure = 1 if p["reference"] == "1atm" else R * temperature * 1000 / atm
    pressure_tolerance = 0.0001 if p["reference"] == "1atm" else 0.005
    if (
        abs(temperature - p["temperature_k"]) > 0.001
        or abs(source_pressure - pressure) > pressure_tolerance
    ):
        raise ValueError("temperature_or_reference_pressure_mismatch")


def _temperature_review(row, record, p, temperatures):
    """Offer only reanalysis of the checked Opt/Freq pair, never a substitute G."""
    check_minimum_modes(record, np.asarray(record["frames"][-1][1]), "followup")
    _population_routes("orca", row, compare_dispersion=True)
    row["temperature_review"] = {
        **temperature_inventory(record, p["temperature_k"], temperatures,
                                selected=p.get("select_thermal_by_temperature")),
        "reference": p["reference"],
    }


def temperature_inventory(record, target, temperatures, *, selected=False):
    """Describe printed tables for checked modes, not a qualified thermal correction."""
    matches = sum(abs(t - target) <= 0.001 for t in temperatures)
    review = dict(requested_temperature_k=target, matching_table_count=matches,
                  printed_temperatures_k=temperatures, frequency_count=len(record["frequencies_cm1"]))
    if len(temperatures) > 1 and matches == 1 and not selected:
        review.update(parameters_patch={"select_thermal_by_temperature": True},
                      next_action="原表已有目标温度,按温度重读并核对压力,无需重投。")
    elif matches:
        review.update(next_action="核对目标温度的唯一表头、原始数值和压力,不按顺序选表。")
    else:
        review.update(next_action=(
            f"先查该构象在 {target:g} K 的原表。若缺表,优先复用已核对的优化几何和频率,"
            "核实质量、对称数、低频处理和参考压力后仅补热化学分析,无需重跑优化。"
            "不得插值或直接套用旧自由能;RRHO 估算不是实测值。"
        ))
    return review


def _read_energy(row, record, spec, conf, p, shift, engine, summary):
    numbers, xyz = record["frames"][-1]
    n = len(numbers)
    expected_state = [spec["charge"], spec["multiplicity"]]
    if (
        numbers != spec["atomnos"]
        or record["state"] != expected_state
        or any(type(v) is not int for v in (*expected_state, *record["state"]))
        or any(type(z) is not int or z < 1 for z in (*numbers, *spec["atomnos"]))
    ):
        raise ValueError("state_or_atom_order_mismatch")
    charge, mult = record["state"]
    nel = sum(numbers) - charge
    if mult < 1 or mult > nel + 1 or (nel - mult + 1) % 2:
        raise ValueError("invalid_multiplicity")
    if "thermal_selection_error" in record:
        row.update(route=record["route"], state=record["state"])
        _temperature_review(row, record, p, record["printed_temperatures_k"])
        raise ValueError(record["thermal_selection_error"])
    if not all(finite(record[k]) for k in ("temperature", "pressure", "freeenergy", "electronic")):
        raise ValueError("nonfinite_thermochemistry")
    correction = record["freeenergy"] - record["electronic"]
    # Keep the readings that explain a rejection without implying inclusion:
    # only "used" rows receive a population in _ensemble.
    row.update(
        electronic_hartree=record["electronic"],
        printed_g_hartree=record["freeenergy"],
        thermal_correction_hartree=correction,
        observed_pressure_atm=record["pressure"],
        observed_temperature_k=record["temperature"],
        rotational_symmetry_number=record.get("rotational_symmetry_number"),
        route=record["route"],
        state=record["state"],
    )
    if finite(record.get("enthalpy")):
        row["printed_h_hartree"] = record["enthalpy"]
    if "printed_gibbs_correction_hartree" in record:
        printed = record["printed_gibbs_correction_hartree"]
        if not finite(printed) or not math.isclose(printed, correction, rel_tol=0, abs_tol=2e-6):
            raise ValueError("printed_gibbs_correction_mismatch")
        row["printed_gibbs_correction_hartree"] = printed
    if engine == "pyscf" and p.get("recompute_rrho_at_temperature") is True:
        # Keep printed H/G and observed conditions above, separate from the evaluated state.
        rrho = row["recomputed_rrho"] = record["recomputed_rrho"]
        check_thermal_reference(p, rrho["temperature_k"], record["pressure"])
        row["thermal_correction_hartree"] = rrho["g_hartree"] - record["electronic"]
        record = dict(record, freeenergy=rrho["g_hartree"], enthalpy=rrho["h_hartree"])
    else:
        if (engine == "orca" and p.get("ensemble_only") and "followup_summary" in row
                and "optimization" in conf and abs(record["temperature"] - p["temperature_k"]) > 0.001):
            _temperature_review(row, record, p, [record["temperature"]])
        check_thermal_reference(p, record["temperature"], record["pressure"])
    if not np.isfinite(xyz).all():
        raise ValueError("nonfinite_coordinates")
    freqs = record["frequencies_cm1"]
    linear = np.linalg.matrix_rank(np.array(xyz) - np.mean(xyz, axis=0), tol=1e-5) == 1
    ts = spec["role"] == "ts"
    imaginary_modes = [
        {"mode_index": index, "frequency_cm1": value}
        for index, value in enumerate(freqs)
        if finite(value) and value < 0
    ]
    expected_mode_count = 3 * n - (5 if linear else 6)
    row.update(
        expected_mode_count=expected_mode_count,
        imaginary_cm1=[mode["frequency_cm1"] for mode in imaginary_modes],
        imaginary_modes=imaginary_modes,
    )
    if (
        spec["role"] not in ("ts", "minimum")
        or n < 2
        or len(freqs) != expected_mode_count
        or not all(finite(v) and v != 0 for v in freqs)
        or len(imaginary_modes) != int(ts)
    ):
        raise ValueError("stationary_point_modes_invalid")
    row.update(
        frequencies_cm1=freqs,
        standard_shift_hartree=shift,
    )
    # The printed G already contains the engine's rotational entropy convention.
    # Never apply a second correction or alter the number of conformational wells.
    if "expected_rotational_symmetry_number" in conf:
        expected = conf["expected_rotational_symmetry_number"]
        if type(expected) is not int or expected < 1:
            raise ValueError("positive_integer_rotational_symmetry_number_required")
        row["expected_rotational_symmetry_number"] = expected
        if row["rotational_symmetry_number"] is None:
            raise ValueError("printed_rotational_symmetry_number_missing")
        if row["rotational_symmetry_number"] != expected:
            raise ValueError("rotational_symmetry_number_mismatch")
    if ts and record.get("geometry_constraints"):
        raise ValueError("unconstrained_transition_state_required")
    if ts and (minimum := p.get("ts_min_abs_imaginary_cm1")) is not None:
        if not finite(minimum) or minimum <= 0:
            raise ValueError("positive_ts_imaginary_frequency_threshold_required")
        if abs(imaginary_modes[0]["frequency_cm1"]) < minimum:
            raise ValueError("ts_imaginary_frequency_below_threshold")
    qh = cp = 0.0
    if "qh_cutoff_cm1" in p:
        if record.get("quasi_rrho_printed"):
            raise ValueError("already_quasi_rrho")
        qh = entropy_floor(
            {**record, "vibfreqs": [v for v in freqs if v > 0]},
            p["qh_cutoff_cm1"],
            p.get("rrho_confirmed"),
        )["delta_g_hartree"]
    if "fragments" in conf:
        report = analyze_fragments(engine, conf["fragments"], summary)
        total = report["components"]["complex"]
        if (
            total["atomnos"] != numbers
            or [total["charge"], total["multiplicity"]] != record["state"]
            or any(total[k] != p[k] for k in ("method", "basis", "environment"))
            or total.get("solvation_model") != p.get("solvation_model")
            or not np.allclose(xyz, total["xyz_angstrom"], atol=1e-5, rtol=0)
        ):
            raise ValueError("fragment_reference_mismatch")

        if (
            abs(Energy.model_validate(total).eh - record["electronic"]) > 1e-6
            or "bsse" not in report
        ):
            raise ValueError("raw_electronic_energy_or_ghost_set_mismatch")
        cp = report["bsse"]["hartree"]
        row["fragments"] = report
    row.update(
        qh_shift_hartree=qh, bsse_hartree=cp, g_hartree=record["freeenergy"] + shift + qh + cp
    )
    if record.get("quasi_rrho_printed"):
        row["quasi_rrho_printed"] = True
    enthalpy = record.get("enthalpy")
    enthalpy_correction = record.get("printed_enthalpy_correction_hartree")
    if finite(enthalpy):
        if enthalpy_correction is not None:
            if finite(enthalpy_correction):
                row["printed_enthalpy_correction_hartree"] = enthalpy_correction
            if not finite(enthalpy_correction) or not math.isclose(
                enthalpy - record["electronic"], enthalpy_correction, rel_tol=0, abs_tol=2e-6,
            ):
                row["enthalpy_reason"] = "printed_enthalpy_correction_mismatch"
                return
        row["h_hartree"] = enthalpy + cp
    else:
        row["enthalpy_reason"] = record.get("enthalpy_reason", "printed_enthalpy_unavailable")


def _route_corrections(engine: str, route: str) -> dict[str, list[str]]:
    """Literal evidence only: an absent dispersion keyword is not a claim about defaults."""
    text = route.upper()
    if engine == "gaussian":
        dispersion = re.findall(r"\bEMPIRICALDISPERSION\s*=\s*\(?\s*([A-Z0-9_-]+)", text)
    else:
        dispersion = re.findall(r"(?<!\S)(?:D2|D3(?:BJ|ZERO|\(BJ\))?|D4|NODISP)(?!\S)", text)
    solvent = re.findall(r"\b(?:SMD|CPCM|COSMO|IEFPCM|PCM)\b", text)
    return {"dispersion_keywords": sorted(set(dispersion)), "solvation_keywords": sorted(set(solvent))}


def _population_routes(engine: str, row: dict[str, Any], *, compare_dispersion: bool) -> None:
    """Check each stage before accepting geometry or treating it as a duplicate reference."""
    reference = row["route_corrections"] = _route_corrections(engine, row["route"])
    if parent := row.get("optimization"):
        parent["route_corrections"] = _route_corrections(engine, parent["route"])
        if compare_dispersion and parent["route_corrections"] != reference:
            raise ValueError("optimization_frequency_route_corrections_mismatch")
        if parent["route_corrections"]["solvation_keywords"] != reference["solvation_keywords"]:
            raise ValueError("optimization_frequency_solvation_keywords_mismatch")
    if point := row.get("single_point"):
        high = point["route_corrections"] = _route_corrections(engine, point["route"])
        if high["solvation_keywords"] != reference["solvation_keywords"]:
            raise ValueError("single_point_solvation_keywords_mismatch")


def _ensemble(rows: list[dict[str, Any]], rt: float, temperature: float) -> dict[str, Any]:
    valid = [r for r in rows if r["status"] == "used"]
    if not valid:
        return {"status": "blocked", "used": 0, "requested": len(rows)}
    reference = min(valid, key=lambda row: row["g_hartree"])
    minimum = reference["g_hartree"]
    weights = np.array([math.log(r["degeneracy"]) - (r["g_hartree"] - minimum) / rt for r in valid])
    logz = float(logsumexp(weights))
    missing = [r for r in rows if r["status"] != "used"]
    bias = population = None
    if all(
        finite(r.get("lower_bound_kj_mol")) and type(r["degeneracy"]) is int and r["degeneracy"] > 0
        for r in missing
    ):
        upper = float(
            logsumexp(
                [logz]
                + [math.log(r["degeneracy"]) - r["lower_bound_kj_mol"] / (rt * KJ) for r in missing]
            )
        )
        bias = (upper - logz) * rt * KJ
        population = -math.expm1(logz - upper)
    for row, w in zip(valid, weights, strict=True):
        row["weight"] = math.exp(float(w) - logz)
        row["reference_conformer_index"] = reference["index"]
        row["relative_g_kj_mol"] = (row["g_hartree"] - minimum) * KJ
    free_energy = minimum - rt * logz
    enthalpy = None
    entropy = None
    if all("h_hartree" in row for row in valid):
        enthalpy = math.fsum(row["weight"] * row["h_hartree"] for row in valid)
        entropy = (enthalpy - free_energy) * KJ * 1000 / temperature
    return {
        "status": "complete" if len(valid) == len(rows) else "partial",
        "used": len(valid),
        "requested": len(rows),
        "g_hartree": free_energy,
        "h_hartree": enthalpy,
        "s_j_mol_k": entropy,
        "enthalpy_status": "unavailable" if enthalpy is None else "complete" if not missing else "partial",
        "relative_partition": math.exp(logz),
        "minimum_hartree": minimum,
        "minimum_conformer_index": reference["index"],
        "weight_scope": "accepted_only" if missing else "all_requested",
        "missing_weight_upper": population,
        "free_energy_bias_upper_kj_mol": bias,
    }


def _reaction_solvents(row: dict[str, Any], participants: set[str], conformers: list[dict[str, Any]]) -> None:
    """Conformers are already uniform within a species. Check only this equation's terms."""
    evidence = {
        c["species"]: c["route_corrections"]["solvation_keywords"]
        for c in conformers if c["species"] in participants and c["status"] == "used"
    }
    if any(evidence.values()):
        row["solvation_keywords_by_species"] = evidence
        if len({tuple(keywords) for keywords in evidence.values()}) > 1:
            raise ValueError("mixed_reaction_solvation_keywords")


def _molecular_terms(
    reaction: dict[str, Any], species: dict[str, Any], ensembles: dict[str, Any],
) -> dict[str, Any]:
    """Keep declared terms even on rejection. No reservoir or transition state is a molecular side."""
    exchange = reaction.get("exchange")
    items = []
    if exchange is None:
        for role, sign in (("reactants", -1), ("products", 1)):
            if not isinstance(reaction[role], dict):
                raise ValueError("positive_stoichiometry_required")
            for name, count in reaction[role].items():
                items.append((role, name, sign * count if type(count) is int and count > 0 else None))
    else:
        for role, sign in (("initial", -1), ("final", 1), ("reference_initial", 1), ("reference_final", -1)):
            if role in exchange:
                items.append((role, exchange[role], sign))
    terms: list[dict[str, Any]] = []
    inventory: Counter[int] = Counter()
    charge = 0
    known = (bool(reaction["reactants"]) and bool(reaction["products"]) if exchange is None
             else len(items) == (2 if "reference" in exchange else 4))
    for role, name, coefficient in items:
        spec = species.get(name, {})
        group = ensembles.get(name, {})
        term: dict[str, Any] = dict(
            role=role, species=name, signed_coefficient=coefficient,
            ensemble_status=group.get("status", "undefined_species"), used=group.get("used"), requested=group.get("requested"),
        )
        terms.append(term)
        if not spec or coefficient is None or type(spec.get("charge")) is not int or not spec.get("atomnos"):
            known = False
            continue
        atoms = Counter(spec["atomnos"])
        term.update(declared_charge=spec["charge"], declared_atom_counts={str(z): n for z, n in atoms.items()})
        charge += coefficient * spec["charge"]
        inventory.update({z: coefficient * n for z, n in atoms.items()})
        for field in ("g_hartree", "h_hartree"):
            if finite(group.get(field)):
                term[field] = group[field]
    balance: dict[str, Any] = {
        "scope": "molecular_exchange_terms_only" if exchange is not None else "products_minus_reactants",
        "terms": terms,
    }
    if known:
        balance["declared_charge_delta"] = charge
        balance["declared_atom_count_delta"] = {str(z): n for z, n in inventory.items() if n}
    return balance


def _irc_sides(
    ts: str, left: dict[str, int], right: dict[str, int], conformers: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Match both ends for each used TS. IRC branch names do not orient a chemical equation."""
    # Used stationary segments are unique across species (see duplicate_conformer_use_degeneracy).
    names = left.keys() | right.keys()
    used = {
        (c["sha256"], c["segment_index"]): c
        for c in conformers if c["status"] == "used" and c["species"] in names
    }
    bindings = []
    for member in conformers:
        if member["species"] != ts or member["status"] != "used":
            continue
        path = member["irc"]
        ends = {}
        for direction, role in path["assignment"].items():
            record = path["records"][role]
            match = used.get((record["sha256"], record["segment"]["segment_index"]))
            if match is None:
                raise ValueError("irc_endpoint_outside_reaction:" + role)
            ends[role] = dict(direction=direction, role=role, species=match["species"], index=match["index"])
        a, b = ends["reactant"], ends["product"]
        if a["species"] not in left or b["species"] not in right:
            if b["species"] not in left or a["species"] not in right:
                raise ValueError("irc_endpoints_not_on_opposite_sides")
            a, b = b, a
        bindings.append(dict(ts_index=member["index"], reactants=a, products=b))
    return bindings


def _same_stationary_route(members):
    # Only ignore job type, never dispersion, solvent or other model options.
    routes = {" ".join(re.sub(r"(?i)(?<!\S)(?:opt(?:ts|=ts|=\(ts,calcfc\))?|freq)(?!\S)",
                              "", r["route"]).casefold().split()) for r in members}
    return len(routes) == 1


def _candidate_gibbs(left, ts, conformers):
    """A + B -> candidate only. No product, IRC, path degeneracies or ensemble weights."""
    names = [*left, ts]
    members = [r for name in names for r in conformers if r["species"] == name]
    if (sum(left.values()) != 2 or ts in left or [r["species"] for r in members] != names
            or any(r["status"] != "used" for r in members[:-1])
            or members[-1].get("reason") != "ts_irc_missing"):
        raise ValueError("two_reactant_molecules_and_one_unlinked_saddle_required")
    saddle = members[-1]
    if (not _same_stationary_route(members)
            or len({r["stationary_identity"] for r in members}) != len(names)
            or any(r["energy_scope"] != "molecular" or r["degeneracy"] != 1 or r["qh_shift_hartree"]
                   or any(k in r for k in ("fragments", "single_point", "optimization", "integrated_rotor",
                                             "external_rotor", "quasi_rrho_printed")) for r in members)):
        raise ValueError("independent_same_model_unit_weight_stationary_records_required")
    # In units of twice the spin, a combined spin must be accessible by coupling A and B.
    u, v = [r["state"][1] - 1 for r in members[:-1] for _ in range(left[r["species"]])]
    if saddle["state"][1] - 1 not in range(abs(u - v), u + v + 1, 2):
        raise ValueError("incompatible_reactant_and_candidate_spins")
    terms = [dict(species=r["species"], coefficient=1 if r is saddle else -left[r["species"]],
                  printed_g_hartree=r["printed_g_hartree"], path=r["path"], sha256=r["sha256"],
                  segment_index=r["segment_index"]) for r in members]
    raw = math.fsum(t["coefficient"] * t["printed_g_hartree"] for t in terms)
    shift = -saddle["standard_shift_hartree"]  # one candidate minus two separated molecules
    return dict(terms=terms, ts=ts, molecule_count_change=-1, imaginary_cm1=saddle["imaginary_cm1"],
                printed_difference_hartree=raw, included_standard_shift_kj_mol=shift * KJ,
                candidate_minus_reactants_kj_mol=(raw + shift) * KJ,
                connectivity_verified=False, mode_direction_verified=False,
                limitation="Conditional stationary Gibbs difference only; not a verified activation barrier.")


def _candidate_differences(row, left, right, ts, conformers):
    """No IRC: expose only like-for-like stationary electronic readings, not a barrier."""
    if list(left.values()) != [1] or list(right.values()) != [1]:
        return
    names = [next(iter(left)), next(iter(right)), ts]
    members = [r for name in names for r in conformers if r["species"] == name]
    if len(set(names)) != 3 or [r["species"] for r in members] != names:
        return
    a, b, saddle = members
    if (saddle.get("reason") != "ts_irc_missing" or not all(r["status"] == "used" for r in (a, b))
            or any(r["state"] != saddle["state"] or r["energy_scope"] != "molecular"
                   or any(k in r for k in ("fragments", "single_point", "optimization")) for r in members)
            or len({r["stationary_identity"] for r in members}) != 3):
        return
    if not _same_stationary_route(members):
        return
    row["candidate_electronic_differences"] = dict(
        connectivity_verified=False, ts=ts, imaginary_cm1=saddle["imaginary_cm1"],
        ts_minus_minimum_kj_mol={r["species"]: (saddle["electronic_hartree"] - r["electronic_hartree"]) * KJ
                                 for r in (a, b)},
        sources={r["species"]: dict(path=r["path"], sha256=r["sha256"], segment_index=r["segment_index"])
                 for r in members},
        limitation="Stationary electronic differences only; not activation free energies or a verified path.",
    )


def _reaction(row, reaction, species, ensembles, conformers):
    candidate = reaction.get("candidate_only") is True
    check_isotopes = any(
        "isotope_masses_amu" in species[name]
        for name in set(reaction["reactants"])
        | set(reaction.get("products", {}))
        | ({reaction["ts"]} if "ts" in reaction else set())
    )

    def inventory(spec):
        if not check_isotopes:
            return Counter(spec["atomnos"])
        masses = spec.get("isotope_masses_amu")
        if masses is None:
            raise ValueError("isotope_inventory_required_for_all_reaction_species")
        return Counter(zip(spec["atomnos"], (round(v) for v in masses), strict=True))

    def side(coeffs):
        if not coeffs or any(type(v) is not int or v < 1 for v in coeffs.values()):
            raise ValueError("positive_stoichiometry_required")
        atoms = Counter()
        charge = 0
        energy = []
        for name, count in coeffs.items():
            spec = species[name]
            if spec["role"] != "minimum" or not ensembles[name]["used"]:
                raise ValueError("minimum_ensemble_unavailable:" + name)
            atoms.update({z: k * count for z, k in inventory(spec).items()})
            charge += count * spec["charge"]
            energy.append(count * ensembles[name]["g_hartree"])
        return atoms, charge, math.fsum(energy)

    left = reaction["reactants"]
    atoms, charge, a = side(left)
    if candidate:
        ts = reaction["ts"]
        if (species[ts]["role"] != "ts" or species[ts]["charge"] != charge
                or inventory(species[ts]) != atoms):
            raise ValueError("ts_unavailable_or_unbalanced")
        row["candidate_gibbs_difference"] = _candidate_gibbs(left, ts, conformers)
        row["reason"] = "ts_irc_missing"
        return
    right = reaction["products"]
    atoms2, charge2, b = side(right)
    if atoms != atoms2 or charge != charge2:
        raise ValueError("reaction_not_balanced")
    names = set(left) | set(right)
    _reaction_solvents(row, names | ({reaction["ts"]} if "ts" in reaction else set()), conformers)
    row.update(delta_g_kj_mol=(b - a) * KJ, reactants=left, products=right)
    row["delta_h_kj_mol"] = None
    if all(ensembles[name].get("h_hartree") is not None for name in names):
        row["delta_h_kj_mol"] = math.fsum(
            sign * count * ensembles[name]["h_hartree"]
            for sign, side in ((-1, left), (1, right))
            for name, count in side.items()
        ) * KJ
    if "ts" in reaction:
        ts = reaction["ts"]
        if (
            species[ts]["role"] != "ts"
            or species[ts]["charge"] != charge
            or inventory(species[ts]) != atoms
        ):
            raise ValueError("ts_unavailable_or_unbalanced")
        if not ensembles[ts]["used"]:
            _candidate_differences(row, left, right, ts, conformers)
            raise ValueError("ts_unavailable_or_unbalanced")
        row["irc_sides"] = _irc_sides(ts, left, right, conformers)
        names.add(ts)
        g = ensembles[ts]["g_hartree"]
        row.update(ts=ts, forward_barrier_kj_mol=(g - a) * KJ, reverse_barrier_kj_mol=(g - b) * KJ)
    row["status"] = (
        "complete" if all(ensembles[name]["status"] == "complete" for name in names) else "partial"
    )


def _exchange(row, reaction, p, ensembles, conformers):
    args = dict(reaction["exchange"])
    quantity = {"pka": "pka", "reduction": "reduction_potential_v", "pcet": "reduction_potential_v"}.get(args.get("kind"))
    if quantity is not None:
        row[quantity] = None
    absolute = "reference" in args
    keys = (
        ("initial", "final")
        if absolute
        else ("initial", "final", "reference_initial", "reference_final")
    )
    names = {k: args.pop(k) for k in keys}
    if p["environment"] == "gas" or p["target"] != "1M" or len(set(names.values())) != len(keys):
        raise ValueError("distinct_solution_ensembles_at_1M_required")
    if p.get("energy_scope", "molecular") != "molecular":
        raise ValueError("exchange_requires_unambiguous_molecular_energy")
    declared_reference = args.pop("reference_conditions", None)
    if declared_reference is not None:
        if absolute or not isinstance(declared_reference, dict):
            raise ValueError("reference_conditions_only_for_relative_exchange")
        for field, expected in (
            ("temperature_k", p["temperature_k"]), ("standard_state", p["target"]),
            ("solvent", p["environment"]),
        ):
            if declared_reference.get(field) != expected:
                raise ValueError("relative_reference_mismatch:" + field)
    specs = {role: p["species"][name] for role, name in names.items()}
    if any("isotope_masses_amu" in spec for spec in specs.values()):
        if any("isotope_masses_amu" not in spec for spec in specs.values()):
            raise ValueError("isotope_inventory_required_for_all_exchange_species")
        pairs = [("initial", "final")]
        if not absolute:
            pairs.append(("reference_initial", "reference_final"))
        for a, b in pairs:
            left, right = specs[a], specs[b]
            masses = Counter(zip(right["atomnos"], map(round, right["isotope_masses_amu"]), strict=True))
            masses.subtract(zip(left["atomnos"], map(round, left["isotope_masses_amu"]), strict=True))
            if any(delta for isotope, delta in masses.items() if isotope != (1, 1)):
                raise ValueError("isotope_imbalance_or_nonprotium_exchange")
    docs = {}
    for role, name in names.items():
        spec = p["species"][name]
        if spec["role"] != "minimum" or not ensembles[name]["used"]:
            raise ValueError("exchange_minimum_missing:" + name)
        ids = [
            (c["sha256"], c["segment_index"], c["degeneracy"], c["g_hartree"])
            for c in conformers
            if c["species"] == name and c["status"] == "used"
        ]
        docs[role] = {
            "analysis_id": identity(ids),
            "units": {"freeenergy": "hartree"},
            "data": {
                "temperature": p["temperature_k"],
                "atomnos": spec["atomnos"],
                "charge": spec["charge"],
                "freeenergy": ensembles[name]["g_hartree"],
            },
        }
    _reaction_solvents(row, set(names.values()), conformers)
    if absolute:
        values = reservoir_exchange(
            docs["initial"]["data"],
            docs["final"]["data"],
            **args,
            solvent=p["environment"],
            temperature_k=p["temperature_k"],
        )
        values["analysis_ids"] = [d["analysis_id"] for d in docs.values()]
        # A declared computational reservoir still supports a model cycle energy.
        experimental = args["reference"].get("experimental_source")
        if not isinstance(experimental, str) or not experimental.strip():
            values[quantity] = None
            values["observable_reason"] = "experimental_absolute_reference_unavailable"
    else:
        values = relative_exchange(
            **docs, **args, solvent=p["environment"], standard_state=p["target"]
        )
        values["reference_mode"] = "relative"
        if declared_reference is not None:
            values["reference_conditions"] = declared_reference
    row.update(
        values,
        participants=names,
        status="complete"
        if all(ensembles[k]["status"] == "complete" for k in names.values())
        else "partial",
    )


def _check_paired_graph(record, order, smiles, role):
    """An RMSD bound cannot certify proton ownership or stereochemistry."""
    if smiles is None:
        return
    charge, multiplicity = record["state"]
    spec = dict(smiles=smiles, charge=charge, multiplicity=multiplicity)
    frames = record["frames"]
    # Optimizations may start on a different graph. Only the final frame
    # is being handed off; frequency and SP jobs must stay fixed throughout.
    for numbers, xyz in frames[-1:] if role == "optimization" else frames:
        try:
            _checked_geometry(numbers, xyz, spec, order, single_frame=True)
        except ValueError as exc:
            if str(exc) in {"candidate_connectivity_changed", "candidate_stereochemistry_changed"}:
                raise ValueError(f"{role}_{exc}") from exc
            raise


def _single_point_alignment(
    point: dict[str, Any], mapping: list[int], numbers: list[int], reference: list[list[float]], limit: float,
    *, smiles: str | None = None,
) -> float:
    """Check all fixed-nuclei orientations, including the ones before the energy."""
    if any(type(index) is not int for index in mapping) or sorted(mapping) != list(range(len(numbers))):
        raise ValueError("single_point_atom_map_not_bijective")
    maximum = 0.0
    for atoms, positions in point["frames"]:
        if len(atoms) != len(numbers) or [atoms[i] for i in mapping] != numbers:
            raise ValueError("single_point_state_or_atoms_mismatch")
        coords = np.asarray(positions, dtype=float)
        if coords.shape != (len(atoms), 3) or not np.isfinite(coords).all():
            raise ValueError("single_point_state_or_atoms_mismatch")
        distance = _rmsd(numbers, coords[mapping], reference)
        if not finite(distance) or distance > limit:
            raise ValueError("single_point_geometry_mismatch")
        maximum = max(maximum, distance)
    _check_paired_graph(point, mapping, smiles, "single_point")
    return maximum


def _bind_frequency(
    frequency: dict[str, Any], optimized: dict[str, Any], reference: dict[str, Any],
) -> dict[str, Any]:
    if (
        frequency["sha256"] == optimized["sha256"]
        and frequency["segment"]["segment_index"] == optimized["segment"]["segment_index"]
    ):
        raise ValueError("distinct_optimization_and_frequency_segments_required")
    if frequency["state"] != optimized["state"]:
        raise ValueError("optimization_frequency_state_mismatch")
    numbers, positions = optimized["frames"][-1]
    order = reference.get("atom_map", list(range(len(numbers))))
    if any(type(i) is not int for i in order) or sorted(order) != list(range(len(numbers))):
        raise ValueError("optimization_atom_map_not_bijective")
    ordered = [numbers[i] for i in order]
    coords = np.asarray(positions, dtype=float)
    if coords.shape != (len(numbers), 3) or not np.isfinite(coords).all():
        raise ValueError("optimization_final_geometry_invalid")
    threshold = reference["max_rmsd_angstrom"]
    if not finite(threshold) or threshold <= 0:
        raise ValueError("positive_optimization_frequency_rmsd_limit_required")
    distances = []
    for elements, xyz in frequency["frames"]:
        if elements != ordered or np.shape(xyz) != coords.shape or not np.isfinite(xyz).all():
            raise ValueError("optimization_frequency_atoms_or_geometry_invalid")
        distances.append(_rmsd(elements, coords[order], xyz))
    maximum = max(distances)
    if not finite(maximum) or maximum > threshold:
        raise ValueError("optimization_frequency_geometry_mismatch")
    return {
        **{key: optimized[key] for key in ("path", "sha256", "reader", "route", "segment")},
        **({"echoed_candidate_id": optimized["echoed_candidate_id"]} if optimized.get("echoed_candidate_id") else {}),
        "atom_map": order,
        "max_rmsd_angstrom": maximum,
        "rmsd_limit_angstrom": threshold,
    }


def _paired_hess(record: dict[str, Any], parsed: dict[str, Any]) -> dict[str, Any]:
    """Match ORCA displacement evidence, never its optional scalars as thermochemistry."""
    data: dict[str, Any] = parsed["data"]
    if parsed.get("source", {}).get("format") != "hess" or not data.get("vibdisps"):
        raise ValueError("orca_hess_displacements_required")
    if [data.get("charge"), data.get("mult")] != record["state"]:
        raise ValueError("orca_hess_electronic_state_unconfirmed")
    masses = record.get("isotope_masses_amu")
    if not masses or len(masses) != len(data["atommasses"]) or not np.allclose(
        masses, data["atommasses"], rtol=0, atol=0.01,
    ):
        raise ValueError("orca_hess_masses_unconfirmed")
    printed = record["frequencies_cm1"]
    modes = data.get("vibfreqs", [])
    removed = len(modes) - len(printed)
    if (removed not in (5, 6) or any(abs(f) > 0.05 for f in modes[:removed])
            or any(a * b <= 0 for a, b in zip(modes[removed:], printed, strict=True))
            or not np.allclose(modes[removed:], printed, rtol=0, atol=0.05)):
        raise ValueError("orca_hess_frequency_inventory_mismatch")
    for key, reference, limit in (
        ("temperature", "temperature", 0.001), ("electronic_energy_hartree", "electronic", 2e-6),
    ):
        if key in data and not math.isclose(data[key], record[reference], rel_tol=0, abs_tol=limit):
            raise ValueError("orca_hess_" + key + "_mismatch")
    # Atom ordering and coordinates are checked against the mapped TS by
    # check_initial_direction before projecting either IRC displacement.
    return data


def project_irc_mode(
    engine: str, row: dict[str, Any], record: dict[str, Any], conf: dict[str, Any], overlap_limit: float,
    reader: Any, snapshot: Any,
) -> None:
    """Use identical mode evidence before endpoint refinement and at the final barrier."""
    path = row["irc"]
    raw, _ = snapshot(record["path"])
    frame = record["frames"][-1]
    order = row.get("atom_map", list(range(len(frame[0]))))
    try:
        parsed = reader(record["path"], raw, segment_index=row["segment_index"])
    except ERRORS as exc:
        if "irc_mode_source" not in conf or not str(exc).startswith("orca_scientific_data_unavailable:"):
            row["irc_mode_recovery"] = mode_recovery("printed_imaginary_displacement_unavailable")
            raise
        parsed = {}
    try:
        data = parsed.get("data") or {}
        if "irc_mode_source" in conf:
            if data.get("vibdisps"):
                # A companion must not overrule contrary printed displacements.
                check_initial_direction(
                    data, row["imaginary_cm1"][0], frame, order, path, overlap_limit,
                )
            companion = conf["irc_mode_source"]
            filename = companion["path"]
            if engine != "orca" or not isinstance(filename, str) or not filename.lower().endswith(".hess"):
                raise ValueError("orca_hess_displacements_required")
            payload, revision = snapshot(filename)
            if revision != companion.get("expected_sha256"):
                raise ValueError("orca_hess_source_revision_mismatch")
            data = _paired_hess(record, reader(filename, payload, segment_index=0))
            row["irc_mode_source"] = {
                "path": filename, "sha256": revision, "role": "displacements_only",
            }
        row["irc_mode_alignment"] = check_initial_direction(
            data, row["imaginary_cm1"][0], frame, order, path, overlap_limit
        )
        row["vibration_request"] = _vibration_request(engine, row, data, order)
    except ValueError as exc:
        row["irc_mode_recovery"] = mode_recovery(str(exc))
        raise


def _vibration_request(
    engine: str, row: dict[str, Any], data: dict[str, Any], order: list[int],
) -> dict[str, Any]:
    match = row["irc_mode_alignment"]
    source = row.get("irc_mode_source", row)
    witnesses: dict[str, str] = {}
    for record in [row, *row["irc"]["records"].values()]:
        for file in (record, record.get("optimization"), record.get("trajectory")):
            if file:
                witnesses[file["path"]] = file["sha256"]
    binding = dict(
        engine=engine, path=source["path"], sha256=source["sha256"], segment_index=source.get("segment_index", 0),
        mode_index=match["source_mode_index"], frequency_cm1=match["source_frequency_cm1"],
        thermal_mode_index=row["imaginary_modes"][0]["mode_index"], thermal_segment_index=row["segment_index"],
        thermal_path=row["path"], atom_map=order, witnesses=witnesses,
    )
    binding["displacement_digest"] = mode_identity(data, binding)
    return dict(
        operation="vibration", engine=engine, source_path=source["path"], segment_index=binding["segment_index"],
        parameters=dict(mode_index=match["source_mode_index"], amplitude_angstrom=.1, mode_binding=binding),
    )


def _checked_geometry(
    z: list[int], positions: list[list[float]], spec: dict[str, Any], order: list[int], *, single_frame: bool = False,
) -> dict[str, Any]:
    from ase.data import chemical_symbols

    from .molecular_candidates import candidates

    lines = [f"{chemical_symbols[n]} {x} {y} {v}" for n, (x, y, v) in zip(z, positions, strict=True)]
    xyz = "\n".join([str(len(z)), "", *lines, ""])
    checked, = candidates(xyz.encode(), {
        "smiles": spec["smiles"], "charge": spec["charge"], "multiplicity": spec["multiplicity"],
        "rmsd_angstrom": None if single_frame else spec["rmsd_angstrom"], "atom_maps": [order],
    }, single_frame=single_frame)
    return checked


def checked_population(case: dict[str, Any], name: str, *, check_reference: bool = False) -> list[dict[str, Any]]:
    """Reconcile a complete saved ensemble independently of any coordinate or plot request."""
    conditions = case["conditions"]
    group = case["ensembles"][name]
    inventory = [row for row in case["conformers"] if row["species"] == name]
    temperature = conditions["temperature_k"]
    if (conditions.get("ensemble_only") is not True or group["status"] != "complete"
            or not finite(temperature) or temperature <= 0 or not inventory
            or not len(inventory) == group["requested"] == group["used"]
            or any(row["status"] != "used" or type(row["index"]) is not int or row["index"] != index
                   or not finite(row["g_hartree"]) or type(row["degeneracy"]) is not int or row["degeneracy"] < 1
                   for index, row in enumerate(inventory))):
        raise ValueError("complete_thermochemical_ensemble_required")
    rows = [dict(row) for row in inventory]
    recomputed = _ensemble(rows, Boltzmann * temperature / EH, temperature)
    if not finite(group["g_hartree"]) or not math.isclose(
        group["g_hartree"], recomputed["g_hartree"], rel_tol=0, abs_tol=1e-10
    ):
        raise ValueError("ensemble_scene_population_mismatch")
    if any(not finite(row[key]) or not math.isclose(row[key], checked[key], rel_tol=1e-10, abs_tol=1e-14)
           for row, checked in zip(inventory, rows, strict=True) for key in ("weight", "relative_g_kj_mol")):
        raise ValueError("ensemble_scene_population_mismatch")
    if check_reference and (
        group.get("minimum_conformer_index") != recomputed["minimum_conformer_index"]
        or any(row["reference_conformer_index"] != recomputed["minimum_conformer_index"] for row in inventory)
    ):
        raise ValueError("ensemble_reference_conformer_mismatch")
    return inventory


def ensemble_scene(
    table: dict[str, Any], path: str, digest: str, options: dict[str, Any],
    source: Callable[[str], tuple[bytes, str]], readers: dict[str, Any],
) -> dict[str, Any]:
    """Reopen equilibrium structures, not a timeline or an interpolated path."""
    from .molecular_candidates import _preview_scene

    if (not isinstance(options, dict) or options.get("expected_sha256") != digest
            or options.keys() - {"expected_sha256", "species", "case_id", "conformer_indices", "coordinate"}):
        raise ValueError("pinned_ensemble_scene_selection_required")
    if table["schema_version"] == "molecular.cycles.v1":
        runs = [run for run in table["runs"] if run["id"] == options.get("case_id")]
        if "case_id" not in options or len(runs) != 1:
            raise ValueError("unique_ensemble_scene_case_required")
        case = runs[0]
    elif "case_id" not in options:
        case = table
    else:
        raise ValueError("case_id_requires_multi_case_report")
    name = options["species"]
    if not isinstance(name, str) or not name or case.get("schema_version") != "molecular.reaction.v1":
        raise ValueError("explicit_ensemble_scene_species_required")
    conditions = case["conditions"]
    temperature = conditions["temperature_k"]
    rows = checked_population(case, name)
    indices = options.get("conformer_indices", list(range(len(rows))))
    if (not isinstance(indices, list) or not indices
            or any(type(i) is not int or i < 0 or i >= len(rows) for i in indices)
            or len(indices) != len(set(indices))):
        raise ValueError("distinct_ensemble_conformers_required")
    reader = readers[case["engine"]][1]
    structures = []
    smiles = rows[0].get("input_smiles", rows[0]["smiles"])
    if not isinstance(smiles, str):
        raise ValueError("ensemble_scene_molecular_graph_required")
    for i in indices:
        entry = rows[i]
        raw, sha = source(entry["path"])
        if sha != entry["sha256"]:
            raise ValueError("ensemble_scene_source_revision_mismatch")
        parent = entry.get("optimization", {})
        role = "frequency" if parent and not parent.get("internal") else "stationary"
        extra = {"thermal_temperature_k": temperature} if conditions.get("select_thermal_by_temperature") else {}
        record = reader(entry["path"], raw, segment_index=entry["segment_index"], irc_role=role, **extra)
        if (record["segment"]["segment_sha256"] != entry["segment"]["segment_sha256"]
                or record["state"] != entry["state"] or record["state"] != rows[0]["state"]
                or not finite(record["temperature"]) or abs(record["temperature"] - temperature) > 0.001
                or record["freeenergy"] != entry["printed_g_hartree"]
                or record.get("thermal_block") != entry.get("thermal_block")):
            raise ValueError("ensemble_scene_witness_mismatch")
        z, xyz = record["frames"][-1]
        charge, multiplicity = record["state"]
        checked = _checked_geometry(z, xyz, {
            "smiles": smiles, "charge": charge, "multiplicity": multiplicity,
        }, entry["atom_map"], single_frame=True)
        if checked["candidate_id"] != entry["optimized_id"]:
            raise ValueError("ensemble_scene_geometry_mismatch")
        structures.append({**checked, "frame_index": i, "degeneracy": entry["degeneracy"]})
    scene = _preview_scene(structures, options, smiles, path, digest, case["analysis_id"])
    scene["title"] = f"{name} | {temperature:g} K | equilibrium conformers (not a trajectory)"
    if len(indices) == 1:
        scene["title"] = f"{name} | {temperature:g} K | #{indices[0]} | {rows[indices[0]]['weight']:.3%}"
    scene["source"].update(
        analysis_id=case["analysis_id"], species=name, case_id=options.get("case_id"),
        temperature_k=temperature, weight_scope="full_ensemble", engine=case["engine"],
        population_source="saved_ensemble", geometry_source="reopened_frequency_segment",
    )
    for index, frame in zip(indices, scene["source"]["frame_sources"], strict=True):
        entry = rows[index]
        frame["conformer_index"] = index
        frame["optimized_id"] = frame.pop("candidate_id")
        frame.update({key: entry[key] for key in (
            "path", "sha256", "segment_index", "weight", "relative_g_kj_mol", "g_hartree",
            "echoed_candidate_id", "task_id", "task_analysis_id", "thermal_block", "observed_temperature_k",
        ) if key in entry})
    return scene


def _saved_followups(
    engine: str, model: dict[str, Any], species: dict[str, Any], snapshot: Callable[[str], tuple[bytes, str]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read a complete linked inventory. Thermal readers still check every source."""
    selected = species["followup_summary"]
    if ("conformers" in species or not isinstance(selected, dict)
            or set(selected) != {"path", "expected_sha256", "use_single_point"}
            or not isinstance(selected["path"], str) or not selected["path"]):
        raise ValueError("exclusive_ensemble_followup_summary_required")
    corrected = selected["use_single_point"]
    if type(corrected) is not bool or corrected != ("single_point_model" in model):
        raise ValueError("followup_single_point_selection_mismatch")
    raw, digest = snapshot(selected["path"])
    if selected["expected_sha256"] != digest:
        raise ValueError("followup_summary_revision_mismatch")
    document = json.loads(raw)
    if not isinstance(document, dict) or document.get("schema_version") != "molecular.summary.v1":
        raise ValueError("molecular_summary_required")
    links = document.get("followup_review")
    if (not isinstance(links, dict) or links.get("status") != "linked" or links.get("engine") != engine
            or not isinstance(links.get("conformers"), list) or not links["conformers"]):
        raise ValueError("linked_followup_summary_required")
    if corrected and (not isinstance(links.get("single_point_model"), dict)
                      or not isinstance(model["single_point_model"], dict)):
        raise ValueError("followup_single_point_selection_mismatch")
    if (not isinstance(links.get("molecule"), dict) or not isinstance(links.get("electronic_model"), dict)
            or any(species.get(k) != v for k, v in links["molecule"].items())
            or any(model.get(k) != v for k, v in links["electronic_model"].items())
            or (corrected and any(model["single_point_model"].get(k) != v
                                  for k, v in links["single_point_model"].items()))):
        raise ValueError("followup_summary_model_mismatch")
    # No rotor corrections or other operations can be imported by reference.
    allowed = {"path", "expected_sha256", "expected_segment_sha256", "segment_index",
               "task_id", "task_analysis_id", "calculation_id", "atom_map", "candidate_id"}

    def pinned(value: dict[str, Any]) -> dict[str, Any]:
        if (not isinstance(value, dict) or not isinstance(value.get("path"), str)
                or not value["path"] or not value.get("expected_sha256")
                or not value.get("expected_segment_sha256") or type(value.get("segment_index")) is not int):
            raise ValueError("pinned_followup_sources_required")
        return {key: value[key] for key in allowed if key in value}

    members = []
    combined = links.get("scope") == "combined_optimization_frequency"
    for item in links["conformers"]:
        if combined:
            # The optimization input may have been titled before relaxation.
            # Its own printed title and the new child's title are independent.
            member = pinned(item["optimization"])
            if not item.get("candidate_id") or item["single_point"].get("candidate_id") != item["candidate_id"]:
                raise ValueError("followup_single_point_candidate_mismatch")
            member["degeneracy"] = item["degeneracy"]
            if corrected:
                member["single_point"] = pinned(item["single_point"])
            members.append(member)
            continue
        member = pinned(item)
        if not member.get("candidate_id"):
            raise ValueError("pinned_followup_sources_required")
        parent = item["optimization"]
        member["optimization"] = {**pinned(parent), "max_rmsd_angstrom": parent["max_rmsd_angstrom"]}
        member["degeneracy"] = item["degeneracy"]
        if corrected:
            point = pinned(item["single_point"])
            if point.get("candidate_id") != member["candidate_id"]:
                raise ValueError("followup_single_point_candidate_mismatch")
            member["single_point"] = point
        members.append(member)
    return members, {"path": selected["path"], "sha256": digest, "analysis_id": document["analysis_id"],
                     "use_single_point": corrected}


def standard_shift_hartree(temperature: float, reference: str, target: str) -> float:
    """Per-species ideal standard-state change, from the printed reference to the requested target."""
    if (reference, target) == ("1atm", "1bar"):
        return float(Boltzmann * temperature / EH * math.log(bar / atm))
    if reference not in ("1atm", "1M") or target not in ("1atm", "1M"):
        raise ValueError("explicit_temperature_and_standard_states_required")
    return float(Boltzmann * temperature / EH * math.log(R * temperature * 1000 / atm)
                 * ((target == "1M") - (reference == "1M")))


def reaction_batch(engine, version, p, source, reader, *, resolve_task=None):
    only = p.get("ensemble_only", False)
    by_temperature = p.get("select_thermal_by_temperature", False)
    if type(by_temperature) is not bool or (by_temperature and (engine != "orca" or not only)):
        raise ValueError("thermal_temperature_selection_requires_orca_ensemble")
    if type(only) is not bool or (only and p.get("reactions", []) != []):
        raise ValueError("ensemble_only_excludes_reaction_definitions")
    if (only and not p.get("species")) or any(
        spec.get("role") != "minimum" or not spec.get("smiles")
        or not finite(spec.get("rmsd_angstrom")) or spec["rmsd_angstrom"] <= 0
        for spec in p["species"].values() if only or "followup_summary" in spec
    ):
        raise ValueError("ensemble_only_requires_minima_smiles_and_rmsd")
    temperature = p["temperature_k"]
    if (
        not finite(temperature)
        or temperature <= 0
        or p["reference"] not in ("1atm", "1M")
        or (p["target"] not in ("1atm", "1M") and not (
            only and p["environment"] == "gas" and p["reference"] == "1atm" and p["target"] == "1bar"
        ))
    ):
        raise ValueError("explicit_temperature_and_standard_states_required")
    if not all(isinstance(p[k], str) and p[k].strip() for k in ("method", "basis", "environment")):
        raise ValueError("explicit_electronic_model_required")
    rt = Boltzmann * temperature / EH
    shift = standard_shift_hartree(temperature, p["reference"], p["target"])
    cache = {}
    snapshots: dict[str, tuple[bytes, str]] = {}

    task_bindings: list[dict[str, Any]] = []

    def snapshot(path: str) -> tuple[bytes, str]:
        if path not in snapshots:
            snapshots[path] = source(path)
        return snapshots[path]

    def read(spec, role, *, inventory_only=False, smiles=None):
        path = spec["path"]
        raw, digest = snapshot(path)
        # Report a stale pinned SP before diagnosing a different file's geometry.
        if role == "single_point" and spec.get("expected_sha256", digest) != digest:
            raise ValueError("single_point_source_revision_mismatch")
        segment = spec.get("segment_index")
        kind = (
            role
            if role in ("forward", "reverse", "counterpoise", "single_point", "optimization")
            else "frequency"
            if "optimization" in spec
            else "stationary"
        )
        has_trajectory = engine == "orca" and kind in {"forward", "reverse"}
        key = (digest, segment, kind, path if has_trajectory else None, inventory_only)
        if key not in cache:
            try:
                if kind == "counterpoise":
                    rec = reader(path, raw, segment_index=segment, fragment_energy=True)
                elif kind == "single_point":
                    model = p["single_point_model"]
                    if (
                        model["environment"] != p["environment"]
                        or model.get("solvation_model") != p.get("solvation_model")
                        or model["method"] in ("FINAL", "CP", "SCF", "ONIOM")
                    ):
                        raise ValueError("explicit_correlated_model_same_environment_required")
                    rec = reader(
                        path,
                        raw,
                        segment_index=segment,
                        irc_role=kind,
                        summary_level=model["method"],
                    )
                    check_model(rec["route"], model)
                    selection = rec["energy_selection"]
                    if (
                        selection["segment_index"] != rec["segment"]["segment_index"]
                        or selection["level"] != model["method"]
                    ):
                        raise ValueError("single_point_energy_geometry_segment_mismatch")
                else:
                    extra: dict[str, Any] = {"irc_source": source} if has_trajectory else {}
                    if by_temperature and role == "stationary" and not inventory_only:
                        extra["thermal_temperature_k"] = temperature
                    rec = reader(path, raw, segment_index=segment,
                                 irc_role="frequency_inventory" if inventory_only else kind, **extra)
                    check_model(rec["route"], p)
                    if rec.get("energy_scope", "molecular") != p.get("energy_scope", "molecular"):
                        raise ValueError("incompatible_energy_scope")
                    if rec.get("energy_scope") == "oniom" and (
                        not p.get("layer_model")
                        or p["layer_model"].lower() != rec["layer_model"].lower()
                    ):
                        raise ValueError("oniom_layer_model_mismatch")
                cache[key] = rec
            except ERRORS as exc:
                cache[key] = str(exc)
        if isinstance(cache[key], str):
            raise ValueError(cache[key])
        record = {**deepcopy(cache[key]), "sha256": digest, "path": path, "reader": version}
        if role in ("stationary", "single_point"):
            verify_thermal_source(spec, record, kind)
        if role == "stationary" and (parent := record.pop("internal_optimization", None)):
            record["optimization"] = {
                "path": path, "sha256": digest, "reader": version, "route": record["route"],
                "internal": True, "spin_check": check_spin({**parent, "state": record["state"]}, p.get("spin_tolerance")),
                **{key: parent[key] for key in ("segment", "candidate_id", "checkpoint_name_matched")},
            }
        if kind == "frequency":
            reference = spec["optimization"]
            optimized = read(reference, "optimization")
            if role == "stationary":
                verify_thermal_source(reference, optimized, "optimization")
            binding = _bind_frequency(record, optimized, reference)
            if smiles is not None:
                order = spec.get("atom_map", list(range(len(binding["atom_map"]))))
                if any(type(i) is not int for i in order) or sorted(order) != list(range(len(binding["atom_map"]))):
                    raise ValueError("stationary_atom_map_not_bijective")
                parent_order = [binding["atom_map"][i] for i in order]
                _check_paired_graph(optimized, parent_order, smiles, "optimization")
                _check_paired_graph(record, order, smiles, "frequency")
            if role == "stationary":
                binding["spin_check"] = check_spin(optimized, p.get("spin_tolerance"))
                if "candidate_id" in reference:
                    binding["candidate_id"] = reference["candidate_id"]
            record["optimization"] = binding
            if optimized.get("geometry_constraints"):
                record["geometry_constraints"] = True
        return record

    conformers = []
    ensembles = {}
    seen = set()
    species = p["species"]
    for name, spec in species.items():
        rows = []
        geometries = []
        align = None
        followup = None
        # A saved minimum keeps the same task, symmetry and route checks
        # when used as a reactant or product instead of a standalone study.
        population = only or "followup_summary" in spec
        if "followup_summary" in spec:
            inventory, followup = _saved_followups(engine, p, spec, snapshot)
        else:
            inventory = spec["conformers"]
        for i, conf in enumerate(inventory):
            row = dict(
                species=name,
                index=i,
                status="blocked",
                path=conf.get("path"),
                degeneracy=conf.get("degeneracy"),
                lower_bound_kj_mol=conf.get("lower_bound_kj_mol"),
            )
            if followup:
                row["followup_summary"] = followup
            if "candidate_id" in conf:
                row["requested_candidate_id"] = conf["candidate_id"]
            rows.append(row)
            try:
                if type(row["degeneracy"]) is not int or row["degeneracy"] < 1:
                    raise ValueError("positive_integer_degeneracy_required")
                tasks: dict[str, dict[str, Any]] = {}
                if population:
                    conf = dict(conf)
                    for role in ("stationary", "optimization", "single_point"):
                        origin = conf if role == "stationary" else conf.get(role)
                        if not isinstance(origin, dict) or "task_id" not in origin:
                            continue
                        row.setdefault("requested_tasks", {})[role] = origin["task_id"]
                        if resolve_task is None:
                            raise ValueError("analyzed_project_task_required")
                        if origin.get("engine", engine) != engine:
                            raise ValueError("task_engine_mismatch")
                        bound = resolve_task({**origin, "engine": engine})
                        tasks[role] = {k: bound[k] for k in ("task_id", "task_analysis_id", "calculation_id")}
                        task_bindings.append({
                            **tasks[role], "species": name, "index": i, "role": role,
                            "path": bound["path"], "sha256": bound["expected_sha256"],
                            "segment": bound["segment_index"],
                        })
                        if role == "stationary":
                            conf = bound
                            row.update(path=bound["path"], **tasks[role])
                        else:
                            conf[role] = bound
                if "irc_mode_source" in conf and (
                    engine != "orca" or spec.get("role") != "ts" or p.get("irc_min_abs_mode_overlap") is None
                    or not conf.get("expected_sha256") or type(conf.get("segment_index")) is not int
                ):
                    raise ValueError("hess_requires_pinned_orca_ts_and_mode_overlap")
                graph = spec.get("smiles") if spec["role"] == "minimum" else None
                try:
                    record = read(conf, "stationary", smiles=graph)
                except ValueError as exc:
                    if not (engine == "orca" and only and followup and "optimization" in conf and str(exc) in {
                        "orca_unique_matching_thermal_temperature_required", "orca_single_thermal_block_required",
                        "orca_thermal_temperature_mismatch",
                    }):
                        raise
                    # Inventory still passes the same pin, state and parent geometry checks.
                    record = read(conf, "stationary", inventory_only=True, smiles=graph)
                    record["thermal_selection_error"] = str(exc)
                if by_temperature and "thermal_selection_error" not in record:
                    row["thermal_block"] = record["thermal_block"]
                if record.get("echoed_candidate_id"):
                    row["echoed_candidate_id"] = record["echoed_candidate_id"]
                expected_masses = spec.get("isotope_masses_amu")
                if expected_masses is not None:
                    if len(expected_masses) != len(spec["atomnos"]) or any(
                        not finite(mass) or mass <= 0 for mass in expected_masses
                    ):
                        raise ValueError("invalid_isotope_mass_inventory")
                    n = len(spec["atomnos"])
                    mapping = conf.get("atom_map", list(range(n)))
                    if any(type(i) is not int for i in mapping) or sorted(mapping) != list(
                        range(n)
                    ):
                        raise ValueError("stationary_atom_map_not_bijective")
                    row["isotope_masses_amu"] = check_isotopes(expected_masses, record, mapping)
                    if "optimization" in conf:
                        reference = conf["optimization"]
                        optimized = read(reference, "optimization")
                        optimization_map = record["optimization"]["atom_map"]
                        check_isotopes(
                            expected_masses, optimized, [optimization_map[i] for i in mapping]
                        )
                if "optimization" in record:
                    row["optimization"] = {**record["optimization"], **tasks.get("optimization", {})}
                if "candidate_id" in conf:
                    row["candidate_id"] = conf["candidate_id"]
                row["spin_check"] = check_spin(record, p.get("spin_tolerance"))
                if "smiles" in spec:
                    z, positions = record["frames"][-1]
                    checked = _checked_geometry(z, positions, spec, conf.get("atom_map", list(range(len(z)))))
                    if population and checked["smiles"] != spec["smiles"]:
                        # Canonicalization may change the original atom order.
                        row["input_smiles"] = spec["smiles"]
                    row.update(
                        smiles=checked["smiles"],
                        atom_map=checked["atom_map"],
                        optimized_id=checked["candidate_id"],
                    )
                    ordered = [positions[j] for j in checked["atom_map"]]
                    record["frames"][-1] = (checked["atomnos"], ordered)
                    for previous, other in geometries:
                        if population:
                            if align is None:
                                align = _symmetry_alignment(spec["smiles"], expected_masses)
                            distance, permutation = align(ordered, other)
                        else:
                            distance = _rmsd(checked["atomnos"], other, ordered)
                            permutation = list(range(len(ordered)))
                        if distance < spec["rmsd_angstrom"]:
                            row.update(segment_index=record["segment"]["segment_index"],
                                       duplicate_of_conformer_index=previous, duplicate_rmsd_angstrom=distance,
                                       duplicate_atom_map=permutation)
                            raise ValueError("duplicate_optimized_geometry")
                elif "atom_map" in conf:
                    numbers, positions = record["frames"][-1]
                    mapping = conf["atom_map"]
                    if any(type(i) is not int for i in mapping) or sorted(mapping) != list(
                        range(len(numbers))
                    ):
                        raise ValueError("stationary_atom_map_not_bijective")
                    record["frames"][-1] = (
                        [numbers[i] for i in mapping],
                        [positions[i] for i in mapping],
                    )
                    row["atom_map"] = mapping
                row["energy_scope"] = record.get("energy_scope", "molecular")
                if row["energy_scope"] == "oniom":
                    row["layer_model"] = record["layer_model"]
                    if "fragments" in conf or "counterpoise" in conf:
                        raise ValueError("layer_and_cp_combination_unsupported")
                row.update(
                    sha256=record["sha256"],
                    segment_index=record["segment"]["segment_index"],
                    segment=record["segment"],
                )
                key = (row["sha256"], row["segment_index"])
                if key in seen:
                    raise ValueError("duplicate_conformer_use_degeneracy")
                if "counterpoise" in conf and ("fragments" not in conf or engine != "gaussian"):
                    raise ValueError("counterpoise_summary_requires_gaussian_fragments")
                summary = (
                    read(conf["counterpoise"], "counterpoise") if "counterpoise" in conf else None
                )
                _read_energy(row, record, spec, conf, p, shift, engine, summary)
                numbers, coordinates = record["frames"][-1]
                atom_map = row.get("atom_map", list(range(len(numbers))))
                printed_masses = record.get("isotope_masses_amu")
                row["stationary_identity"] = identity([
                    numbers, coordinates, record["state"], record["frequencies_cm1"],
                    [printed_masses[i] for i in atom_map] if printed_masses is not None else None,
                    spec.get("smiles"), row.get("isotope_masses_amu"),
                ])
                if "rotor" in conf:
                    rotor = conf["rotor"]
                    if (
                        "qh_cutoff_cm1" in p
                        or record.get("quasi_rrho_printed")
                        or p.get("rrho_confirmed") is not True
                    ):
                        raise ValueError("rotor_requires_unmodified_rrho")
                    if (
                        rotor["stationary_sha256"] != row["sha256"]
                        or rotor["segment_index"] != row["segment_index"]
                        or rotor["temperature_k"] != temperature
                    ):
                        raise ValueError("rotor_reference_mismatch")
                    index = rotor["mode_index"]
                    modes = record["frequencies_cm1"]
                    if (
                        type(index) is not int
                        or not 0 <= index < len(modes)
                        or modes[index] <= 0
                        or modes[index] != rotor["frequency_cm1"]
                    ):
                        raise ValueError("rotor_mode_mismatch")
                    scan_path = rotor["scan_path"]
                    if scan_path not in snapshots:
                        snapshots[scan_path] = source(scan_path)
                    raw_scan, scan_hash = snapshots[scan_path]
                    if (
                        not raw_scan
                        or scan_hash != rotor["scan_sha256"]
                        or scan_hash == row["sha256"]
                        or not rotor["method"]
                    ):
                        raise ValueError("rotor_scan_evidence_required")
                    lines = raw_scan.decode("utf-8-sig").splitlines()
                    if not lines or lines[0] != "degree,kj_mol":
                        raise ValueError("rotor_scan_units_required")
                    points = np.array([list(map(float, line.split(","))) for line in lines[1:]])
                    if (
                        points.ndim != 2
                        or points.shape[1] != 2
                        or not np.isfinite(points).all()
                        or not np.all(np.diff(points[:, 0]) > 0)
                        or not math.isclose(points[-1, 0] - points[0, 0], 360)
                        or len(points) < 4
                    ):
                        raise ValueError("rotor_full_scan_required")
                    row["scan_max_step_deg"] = float(np.diff(points[:, 0]).max())
                    row["scan_closure_kj_mol"] = float(points[-1, 1] - points[0, 1])
                    model = rotor.get("model", "external")
                    if model == "external":
                        delta = rotor["replacement_minus_rrho_kj_mol"]
                        if not finite(delta):
                            raise ValueError("finite_rotor_correction_required")
                        row["external_rotor"] = rotor
                        row["g_hartree"] += delta / KJ
                        row.pop("h_hartree", None)
                        row["enthalpy_reason"] = "external_rotor_enthalpy_unavailable"
                    elif model == "classical_1d_v1":
                        if any(
                            rotor[field].casefold() != p[field].casefold()
                            for field in ("method", "basis", "environment")
                        ):
                            raise ValueError("rotor_scan_level_mismatch")
                        resolved = classical_rotor(points, modes[index], temperature, rotor)
                        row["integrated_rotor"] = {**rotor, **resolved}
                        row["g_hartree"] += resolved["replacement_minus_rrho_hartree"]
                        if "h_hartree" in row:
                            row["h_hartree"] += resolved["replacement_minus_rrho_enthalpy_hartree"]
                    else:
                        raise ValueError("unknown_rotor_model")
                if "single_point_model" in p or "single_point" in conf:
                    if "fragments" in conf or row["energy_scope"] != "molecular":
                        raise ValueError("composite_requires_uncorrected_molecular_reference")
                    if "single_point_model" not in p:
                        raise ValueError("explicit_single_point_model_required")
                    if "single_point" not in conf:
                        raise ValueError("explicit_single_point_source_required")
                    point = read(conf["single_point"], "single_point")
                    model = p["single_point_model"]
                    limit = model["max_rmsd_angstrom"]
                    if not point["frames"] or point["state"] != record["state"]:
                        raise ValueError("single_point_state_or_atoms_mismatch")
                    if not finite(limit) or limit <= 0:
                        raise ValueError("single_point_geometry_mismatch")
                    mapping = conf["single_point"].get("atom_map", list(range(len(numbers))))
                    distance = _single_point_alignment(point, mapping, numbers, coordinates, limit, smiles=graph)
                    if expected_masses is not None:
                        check_isotopes(expected_masses, point, mapping)
                    delta = point["energy_hartree"] - record["electronic"]
                    row.update(
                        single_point={
                            **tasks.get("single_point", {}),
                            **{
                                k: point[k]
                                for k in (
                                    "route",
                                    "path",
                                    "sha256",
                                    "segment",
                                    "energy_hartree",
                                    "energy_selection",
                                    "state",
                                    "reader",
                                )
                            },
                            "method": model["method"],
                            "basis": model["basis"],
                            "environment": model["environment"],
                            "atom_map": mapping,
                            "frame_count": len(point["frames"]),
                            **({"candidate_id": conf["single_point"]["candidate_id"]}
                               if "candidate_id" in conf["single_point"] else {}),
                            "spin_check": check_spin(point, model.get("spin_tolerance", p.get("spin_tolerance"))),
                        },
                        single_point_rmsd_angstrom=distance,
                        electronic_shift_hartree=delta,
                    )
                    row["g_hartree"] += delta
                    if "h_hartree" in row:
                        row["h_hartree"] += delta
                if spec["role"] == "ts":
                    if "irc" not in conf:
                        row["next_action"] = (
                            "Review the imaginary displacement, then check both IRC directions and match "
                            "their optimized minima to the intended endpoints before claiming connectivity."
                        )
                        raise ValueError("ts_irc_missing")
                    path_parameters = {"spin_tolerance": p.get("spin_tolerance"), **conf["irc"]}
                    if expected_masses is not None:
                        if path_parameters.get("isotope_masses_amu", expected_masses) != expected_masses:
                            raise ValueError("ts_irc_isotope_inventory_mismatch")
                        path_parameters["isotope_masses_amu"] = expected_masses
                    overlap_limit = p.get("irc_min_abs_mode_overlap")
                    if overlap_limit is not None:
                        path_parameters["check_initial_direction"] = True
                    path = assess_paths(path_parameters, read)
                    row["irc"] = path
                    if path["blockers"] and path["blockers"][0] in (
                        "printed_isotope_masses_required", "mapped_isotope_masses_mismatch",
                    ):
                        raise ValueError(path["blockers"][0])
                    if (
                        path["status"] != "matched"
                        or path["atomnos"] != spec["atomnos"]
                        or [path["charge"], path["multiplicity"]] != record["state"]
                    ):
                        raise ValueError("ts_irc_not_matched")
                    for direction in ("forward", "reverse"):
                        if (
                            _rmsd(
                                spec["atomnos"],
                                record["frames"][-1][1],
                                path["records"][direction]["first_angstrom"],
                            )
                            > path["max_rmsd_angstrom"]
                        ):
                            raise ValueError("ts_irc_origin_mismatch")
                    if overlap_limit is not None:
                        project_irc_mode(engine, row, record, conf, overlap_limit, reader, snapshot)
                _population_routes(engine, row, compare_dispersion=population)
                seen.add(key)
                if "smiles" in spec:
                    geometries.append((i, ordered))
                row["status"] = "used"
            except ERRORS as exc:
                row["reason"] = str(exc)
                if row["path"] in snapshots:
                    row["sha256"] = snapshots[row["path"]][1]
        if len({"fragments" in r for r in rows if r["status"] == "used"}) > 1:
            for r in rows:
                if r["status"] == "used":
                    r.update(status="blocked", reason="mixed_cp_and_uncorrected_conformers")
        # Compare independently at each level. A correlated SP may legitimately
        # use a different dispersion treatment from the thermal calculation.
        used = [r for r in rows if r["status"] == "used"]
        if population:
            corrections = {identity([r["route_corrections"], r.get("single_point", {}).get("route_corrections")])
                           for r in used}
            conflict = "mixed_conformer_route_corrections"
        else:
            corrections = {identity(r["route_corrections"]["solvation_keywords"]) for r in used}
            conflict = "mixed_conformer_solvation_keywords"
        if len(corrections) > 1:
            for r in used:
                r.update(status="blocked", reason=conflict)
        # File order cannot arbitrate contradictory statistical weights for
        # byte-identical copies of the very same stationary calculation.
        if population and any(
            r.get("reason") == "duplicate_optimized_geometry"
            and (prior := rows[r["duplicate_of_conformer_index"]])["sha256"] == r["sha256"]
            and prior["segment_index"] == r["segment_index"]
            and prior["degeneracy"] != r["degeneracy"] for r in rows
        ):
            for r in used:
                r.update(status="blocked", reason="conflicting_duplicate_degeneracy")
        ensembles[name] = _ensemble(rows, rt, temperature)
        conformers.extend(rows)
    reactions = []
    for reaction in p.get("reactions", []):
        row = {"label": reaction["label"], "status": "blocked"}
        try:
            if reaction.get("candidate_only") is True:
                if (set(reaction) != {"label", "reactants", "ts", "candidate_only"} or engine != "gaussian"
                        or not isinstance(reaction["reactants"], dict) or not isinstance(reaction["ts"], str)):
                    raise ValueError("gaussian_candidate_requires_only_reactants_and_ts")
            else:
                row["balance"] = _molecular_terms(reaction, species, ensembles)
            if "exchange" in reaction:
                _exchange(row, reaction, p, ensembles, conformers)
            else:
                _reaction(row, reaction, species, ensembles, conformers)
            if "candidate_gibbs_difference" in row:
                row["candidate_gibbs_difference"].update(
                    temperature_k=temperature, reference=p["reference"], target=p["target"],
                )
            # A rejected equation retains its inputs, not evaluated signed contributions.
            for term in row.get("balance", {}).get("terms", []):
                coefficient = term["signed_coefficient"]
                if "g_hartree" in term:
                    term.update(signed_g_hartree=coefficient * term["g_hartree"],
                                included_standard_shift_kj_mol=coefficient * shift * KJ)
                if "h_hartree" in term:
                    term["signed_h_hartree"] = coefficient * term["h_hartree"]
            if "delta_g_kj_mol" in row:
                row["included_standard_shift_kj_mol"] = math.fsum(
                    term["included_standard_shift_kj_mol"] for term in row["balance"]["terms"]
                )
        except ERRORS as exc:
            row["reason"] = str(exc)
        if candidate := row.get("candidate_electronic_differences"):
            name = candidate["ts"]
            parent = candidate["sources"][name]
            state = species[name]
            if engine in ("gaussian", "orca") and "isotope_masses_amu" not in state:
                candidate["irc_prepare_template"] = dict(
                    operation="irc_endpoints", engine=engine, source_path=parent["path"],
                    segment_index=parent["segment_index"], parameters=dict(prepare=dict(
                        phase="paths", directions=["forward", "reverse"], expected_sha256=parent["sha256"],
                        electronic_model={k: p[k] for k in ("method", "basis", "environment", "solvation_model") if k in p},
                        irc={k: state[k] for k in ("atomnos", "charge", "multiplicity")},
                        **({"spin_tolerance": p["spin_tolerance"]} if "spin_tolerance" in p else {}),
                        **({"min_imaginary_cm1": p["ts_min_abs_imaginary_cm1"]} if "ts_min_abs_imaginary_cm1" in p else {}),
                        **({"parent_atom_map": state["conformers"][0]["atom_map"]} if "atom_map" in state["conformers"][0] else {}),
                    )),
                )
        if row["status"] == "blocked":
            row["declared_reaction"] = deepcopy(reaction)
        reactions.append(row)
    if not reactions and not only:
        raise ValueError("reactions_required")
    status = (
        "blocked"
        if all(r["status"] == "blocked" for r in (ensembles.values() if only else reactions))
        else "partial"
        if any(r["status"] != "complete" for r in [*reactions, *ensembles.values()])
        else "complete"
    )
    result = {
        "schema_version": "molecular.reaction.v1",
        "status": status,
        "engine": engine,
        "reader": version,
        "analysis_id": identity(
            [engine, version, p, [(k, v[1]) for k, v in snapshots.items()]]
            + ([task_bindings] if task_bindings else [])
        ),
        "conditions": {k: v for k, v in p.items() if k not in ("species", "reactions")},
        "parse_count": len(cache),
        "conformers": conformers,
        "ensembles": ensembles,
        "reactions": reactions,
        "scientifically_qualified": False,
    }
    if p.get("include_enthalpy_evidence") is True:
        evidence = {}
        for row in conformers:
            if row["status"] != "used" or "h_hartree" not in row:
                continue
            evidence.setdefault(row["sha256"], {})[str(row["segment_index"])] = dict(
                kind="standard_enthalpy", temperature_k=temperature, reference_state=p["target"],
                source_sha256=row["sha256"], unit="hartree", value=row["h_hartree"],
                evidence_ref=f"{row['path']}@{row['segment_index']}:printed_enthalpy_and_declared_corrections",
            )
        complete = status == "complete" and sum(map(len, evidence.values())) == len(conformers)
        result["enthalpy_evidence_status"] = "complete" if complete else "insufficient"
        result["enthalpy_evidence"] = evidence if complete else None
    return result
