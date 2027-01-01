"""RDKit molecular preparation worker, run with the configured chemistry Python.

These are initial molecular geometries, not quantum-chemical acceptance checks.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import sys
from pathlib import Path
from typing import Any

# This worker runs as a subprocess under the chemistry Python, which need not
# have the project packages installed. Resolve them from this file's location
# (same layout in the source tree and in the portable install).
_ROOT = Path(__file__).resolve().parents[3]
for _src in sorted((_ROOT / "packages").glob("*/src")):
    if str(_src) not in sys.path:
        sys.path.append(str(_src))


class PreparationError(ValueError):
    pass


def boundary(payload: dict[str, Any], *, status: str = "ok") -> dict[str, Any]:
    return {
        "status": status,
        "warnings": [],
        "blockers": [],
        "input_refs": [],
        "output_refs": [],
        "side_effect_level": "P2_local_file_write" if status == "ok" else "P0_readonly",
        "publication_ready": False,
        "can_promote_to_success": False,
        "provenance": {"engine": "rdkit", "boundary": "initial molecular geometry only"},
        **payload,
    }


def load_molecule(args: dict[str, Any], *, source_info: dict[str, Any] | None = None) -> Any:
    from chem_compute_core.project_structure_io import read_sd_record, read_xyz_record, sd_identity
    from rdkit import Chem

    source = args.get("input_path")
    if "component_index" in args and (
        not source or Path(source).suffix.lower() not in {".mol", ".sdf"}
    ):
        raise PreparationError("component_selection_requires_sd_record")
    if not source:
        if "frame" in args:
            raise PreparationError("frame_requires_input_path")
        mol = Chem.MolFromSmiles(args.get("smiles") or "")
        if mol is None or not mol.GetNumAtoms():
            raise PreparationError("invalid_smiles")
        return Chem.AddHs(mol)
    path = Path(source)
    content = path.read_bytes()
    frame = args.get("frame")
    if source_info is not None:
        source_info["source_sha256"] = hashlib.sha256(content).hexdigest()
    if path.suffix.lower() == ".xyz":
        from chem_compute_core.molecular_candidates import check_xyz_graph

        if not args.get("smiles"):
            raise PreparationError("xyz_topology_required")
        mol = load_molecule({"smiles": args["smiles"]})
        try:
            xyz, info = read_xyz_record(content, frame)
        except ValueError as exc:
            raise PreparationError(str(exc)) from exc
        if xyz.pbc.any() or xyz.constraints or "declared_bonds" in info:
            raise PreparationError("plain_unconstrained_xyz_required")
        if xyz.get_chemical_symbols() != [a.GetSymbol() for a in mol.GetAtoms()]:
            raise PreparationError("xyz_smiles_atom_sequence_mismatch")
        conformer = Chem.Conformer(len(xyz))
        for i, point in enumerate(xyz.positions):
            conformer.SetAtomPosition(i, point.tolist())
        mol.AddConformer(conformer, assignId=True)
        if "charge" in info and info["charge"]["value"] != Chem.GetFormalCharge(mol):
            raise PreparationError("candidate_electronic_state_mismatch")
        if "spin_multiplicity" in info:
            mol.SetProp("multiplicity", str(info["spin_multiplicity"]["value"]))
        try:
            check_xyz_graph(mol)
        except ValueError as exc:
            raise PreparationError(str(exc)) from exc
        if source_info is not None:
            source_info.update(
                source_frame=info["frame_index"], output_to_source=list(range(len(xyz)))
            )
        return mol
    if args.get("smiles"):
        raise PreparationError("ambiguous_input_and_smiles")
    if path.suffix.lower() not in {".mol", ".sdf"}:
        raise PreparationError("unsupported_molecular_input_format")
    try:
        mol, _, index, _ = read_sd_record(content, frame)
        graph = sd_identity(mol)
        source_rows = list(range(mol.GetNumAtoms()))
        if "component_index" in args:
            selected = args["component_index"]
            groups: list[tuple[int, ...]] = []
            fragments = Chem.GetMolFrags(mol, asMols=True, fragsMolAtomMapping=groups)
            if type(selected) is not int or not 0 <= selected < len(fragments):
                raise PreparationError("molecular_component_index_out_of_range")
            if len(fragments) > 1:
                source_rows = list(groups[selected])
                mol = fragments[selected]
                # A product inherits neither the salt's state nor index lists in its old row space.
                for field in mol.GetPropNames():
                    mol.ClearProp(field)
                lookup = {old: new for new, old in enumerate(source_rows)}
                donors = [lookup[i] for i in graph["donor_idx0"] or [] if i in lookup]
                if donors:
                    mol.SetProp("donor_idx0", ",".join(map(str, donors)))
                mol.SetProp("charge", str(Chem.GetFormalCharge(mol)))
                graph = sd_identity(mol)
            if source_info is not None:
                source_info.update(
                    source_component_index=selected, source_component_count=len(groups)
                )
    except ValueError as exc:
        raise PreparationError(str(exc)) from exc
    result = Chem.AddHs(mol, addCoords=True)
    if source_info is not None:
        count = mol.GetNumAtoms()
        source_info.update(
            source_frame=index,
            donor_idx0=graph["donor_idx0"],
            spin_multiplicity=graph["spin_multiplicity"]["value"],
            output_to_source=[*source_rows, *([None] * (result.GetNumAtoms() - count))],
        )
    return result


def optimize_conformers(mol: Any, conf_ids: list[int]) -> tuple[str, list[dict[str, Any]]]:
    from rdkit.Chem import AllChem

    props = (
        AllChem.MMFFGetMoleculeProperties(mol) if AllChem.MMFFHasAllMoleculeParams(mol) else None
    )
    if props is not None:
        force_field = "MMFF94"
    elif AllChem.UFFHasAllMoleculeParams(mol):
        force_field = "UFF"
    else:
        raise PreparationError("force_field_parameters_unavailable")
    results = []
    for conf_id in conf_ids:
        row: dict[str, Any] = {"conformer_id": conf_id, "energy": None, "converged": False}
        try:
            ff = (
                AllChem.MMFFGetMoleculeForceField(mol, props, confId=conf_id)
                if force_field == "MMFF94"
                else AllChem.UFFGetMoleculeForceField(mol, confId=conf_id)
            )
            if ff is None:
                raise PreparationError("force_field_setup_failed")
            status = int(ff.Minimize(maxIts=500))
            energy = float(ff.CalcEnergy())
            row["optimization_code"] = status
            if not math.isfinite(energy):
                raise PreparationError("nonfinite_force_field_energy")
            row.update(energy=energy, converged=status == 0)
            if status != 0:
                row["error"] = "optimization_not_converged"
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        results.append(row)
    return force_field, results


def _ordered_preview_smiles(mol: Any) -> str | None:
    """Offer a file-derived traversal only when AddHs reconstructs the exact SD rows."""
    from rdkit import Chem

    if any(atom.GetIsotope() for atom in mol.GetAtoms()):
        return None
    smiles = Chem.MolToSmiles(Chem.RemoveHs(mol), canonical=False, isomericSmiles=True)
    graph = Chem.MolFromSmiles(smiles)
    if graph is None or any(str(s.specified) == "Unspecified" for s in Chem.FindPotentialStereo(graph)):
        return None
    restored = Chem.AddHs(graph)
    if [a.GetAtomMapNum() for a in mol.GetAtoms()] != [a.GetAtomMapNum() for a in restored.GetAtoms()]:
        return None
    # Comparing unlabelled SMILES would miss a permutation of like elements.
    source = Chem.Mol(mol)
    for copy in (source, restored):
        for atom in copy.GetAtoms():
            atom.SetAtomMapNum(atom.GetIdx() + 1)
    return smiles if Chem.MolToSmiles(source) == Chem.MolToSmiles(restored) else None


def prepare_molecule(action: str, args: dict[str, Any]) -> dict[str, Any]:
    from rdkit import Chem, rdBase
    from rdkit.Chem import AllChem

    output = Path(args["output_path"])
    if output.exists() or output.is_symlink():
        raise PreparationError("output_already_exists")
    fmt = str(args.get("output_format") or output.suffix.lstrip(".") or "xyz").lower()
    if fmt not in {"xyz", "mol", "sdf"}:
        raise PreparationError("unsupported_molecular_output_format")
    ensemble = args.get("write_converged_sdf", False)
    if type(ensemble) is not bool or (ensemble and (
        action != "conformer_search" or fmt != "sdf" or output.suffix.lower() != ".sdf"
        or not args.get("optimize", True) or not args.get("embed_3d", True)
    )):
        raise PreparationError("converged_ensemble_requires_sdf_search")
    args = dict(args)
    identity: dict[str, Any] = {}
    if action == "from_pubchem":
        import pubchempy as pcp

        # ETKDG builds its own conformer. PubChem's 3-D records can omit SMILES.
        compounds = pcp.get_compounds(args["query"], "name")
        if not compounds:
            raise PreparationError("pubchem_not_found")
        if len(compounds) != 1:
            raise PreparationError("pubchem_ambiguous_name")
        record = compounds[0]
        smiles = getattr(record, "smiles", None) or getattr(record, "isomeric_smiles", None)
        if not smiles:
            raise PreparationError("pubchem_isomeric_smiles_missing")
        args["smiles"] = smiles
        identity = {"pubchem_cid": record.cid, "source_smiles": smiles}
    embed = args.get("embed_3d", True)
    optimize = args.get("optimize", embed)
    if not embed and optimize:
        raise PreparationError("three_dimensional_embedding_required_for_optimization")
    mol = load_molecule(args, source_info=identity)
    if args.get("input_path") and action == "mmff_optimize":
        if not mol.GetConformer().Is3D():
            raise PreparationError("three_dimensional_input_required")
        conf_ids = [mol.GetConformer().GetId()]
        geometry_source = "input_coordinates"
    elif embed:
        count = args.get("num_conformers", 1)
        if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 200:
            raise PreparationError("invalid_num_conformers")
        params = AllChem.ETKDGv3()
        conf_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=count, params=params))
        if not conf_ids:
            raise PreparationError("conformer_embedding_failed")
        geometry_source = "ETKDGv3"
    else:
        conf_ids = [AllChem.Compute2DCoords(mol)]
        geometry_source = "two_dimensional_layout"
    if not all(
        math.isfinite(value)
        for conf_id in conf_ids
        for point in mol.GetConformer(conf_id).GetPositions()
        for value in point
    ):
        raise PreparationError("nonfinite_coordinates")
    force_field = None
    energy = None
    results: list[dict[str, Any]] = []
    selected = conf_ids[0]
    converged: list[dict[str, Any]] = []
    if optimize:
        force_field, results = optimize_conformers(mol, conf_ids)
        converged = [row for row in results if row["converged"]]
        if not converged:
            return boundary(
                {
                    "blockers": ["no_converged_conformer"],
                    "conformers": results,
                    "force_field": force_field,
                },
                status="BLOCK",
            )
        best = min(converged, key=lambda row: row["energy"])
        energy, selected = best["energy"], best["conformer_id"]
    if not all(
        math.isfinite(v) for point in mol.GetConformer(selected).GetPositions() for v in point
    ):
        raise PreparationError("nonfinite_coordinates")
    # A V2000 CTAB would silently truncate wide atom map labels on readback.
    labels = [atom.GetAtomMapNum() for atom in mol.GetAtoms()]
    wide_labels = any(label > 999 for label in labels)
    text = (
        Chem.MolToXYZBlock(mol, confId=selected)
        if fmt == "xyz"
        else Chem.MolToMolBlock(mol, confId=selected, forceV3000=wide_labels)
    )
    identity["canonical_smiles"] = Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True)
    if fmt == "sdf":
        from chem_compute_core.project_structure_io import read_sd_record, sd_frame_offsets

        # Preserve declared atom references, never carry over an old geometry's energy.
        fields = [
            name
            for name in mol.GetPropNames()
            if name in {"charge", "multiplicity"} or name.endswith("_idx0")
        ]
        if "source_sha256" in identity:
            if "source_component_index" in identity:
                mol.SetProp("source_component_index", str(identity["source_component_index"]))
                fields.append("source_component_index")
            for name in ("source_sha256", "source_frame", "output_to_source"):
                mol.SetProp(
                    name,
                    str(identity[name])
                    if name != "output_to_source"
                    else json.dumps(identity[name]),
                )
                fields.append(name)
        buf = io.StringIO()
        ranked = sorted(converged, key=lambda row: (row["energy"], row["conformer_id"]))
        with Chem.SDWriter(buf) as writer:
            if ensemble:
                fields.append("cc_rdkit_screening")
            writer.SetForceV3000(wide_labels)
            writer.SetProps(fields)
            if not ensemble:
                writer.write(mol, confId=selected)
            else:
                for index, row in enumerate(ranked):
                    conf_id = row["conformer_id"]
                    if not mol.GetConformer(conf_id).Is3D():
                        raise PreparationError("conformer_requires_three_dimensional_geometry")
                    row["output_frame_index"] = index
                    screening = dict(
                        force_field=force_field, conformer_id=conf_id, reference_conformer_id=selected,
                        energy_kcal_mol=row["energy"], relative_energy_kcal_mol=row["energy"] - energy,
                    )
                    mol.SetProp("cc_rdkit_screening", json.dumps(screening, allow_nan=False))
                    writer.write(mol, confId=conf_id)
        text = buf.getvalue()
        data = text.encode()
        offsets = list(sd_frame_offsets(data))
        if len(offsets) != (len(ranked) if ensemble else 1):
            raise PreparationError("conformer_sdf_record_count_mismatch")
        for i, (start, end) in enumerate(offsets):
            check = read_sd_record(data[start:end])[0]
            if (
                check.GetNumAtoms() != mol.GetNumAtoms()
                or check.GetNumBonds() != mol.GetNumBonds()
                or [atom.GetAtomMapNum() for atom in check.GetAtoms()] != labels
                or not check.HasSubstructMatch(mol, useChirality=True)
            ):
                raise PreparationError("conformer_graph_round_trip_mismatch")
            if ensemble and json.loads(check.GetProp("cc_rdkit_screening"))["conformer_id"] != ranked[i]["conformer_id"]:
                raise PreparationError("conformer_sdf_identity_mismatch")
        if ensemble:
            identity.update(
                output_sha256=hashlib.sha256(data).hexdigest(), sd_frame_count=len(offsets),
                energy_scope="converged_force_field_screening_not_gibbs",
            )
            preview = None
            if len(Chem.GetMolFrags(mol)) == 1:
                preview = args.get("smiles") or _ordered_preview_smiles(mol)
            if preview:
                identity["candidate_preview_parameters"] = {
                    "smiles": preview, "charge": Chem.GetFormalCharge(mol),
                    "review_only": True, "expected_sha256": identity["output_sha256"],
                }
    # Serialize completely before attempting an exclusive creation.
    from chem_compute_core.file_output import publish_new_bytes

    output.parent.mkdir(parents=True, exist_ok=True)
    publish_new_bytes(output, text.encode())
    warnings = ["some_conformers_failed"] if any(not r["converged"] for r in results) else []
    components = len(Chem.GetMolFrags(mol))
    if components > 1:
        warnings.append("fragment_relative_placement_not_qualified")
    return boundary(
        {
            "output_path": str(output),
            "output_refs": [str(output)],
            "input_refs": [args["input_path"]] if args.get("input_path") else [],
            "atom_count": mol.GetNumAtoms(),
            "bond_count": mol.GetNumBonds(),
            "component_count": components,
            "formal_charge": Chem.GetFormalCharge(mol),
            "output_format": fmt,
            "coordinate_dimension": 3 if mol.GetConformer(selected).Is3D() else 2,
            "geometry_source": geometry_source,
            **identity,
            "conformer_count": len(conf_ids),
            "selected_conformer_id": selected,
            "conformers": results,
            "energy": energy,
            "energy_unit": "kcal/mol" if energy is not None else None,
            "force_field": force_field,
            "optimization_status": "converged" if optimize else "not_requested",
            "warnings": warnings,
            "method_profile": {
                "profile_id": "rdkit-initial-geometry.v1",
                "rdkit_version": rdBase.rdkitVersion,
                "embedding": geometry_source,
                "force_field": force_field,
                "max_iterations": 500 if optimize else None,
                "acceptance": "initial_geometry_only",
            },
        }
    )


def inspect_xyz(args: dict[str, Any]) -> dict[str, Any]:
    from rdkit import Chem

    path = Path(args["input_path"])
    if path.is_symlink() or not 0 < path.stat().st_size <= 2_000_000:
        raise PreparationError("molecular_geometry_missing_or_unsafe")
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    try:
        count = int(lines[0])
    except (ValueError, IndexError) as exc:
        raise PreparationError("invalid_xyz") from exc
    if len(lines) > 1 and any(
        key in lines[1].lower() for key in ("lattice=", "pbc=", "properties=")
    ):
        raise PreparationError("plain_nonperiodic_xyz_required")
    if count < 1 or len(lines) < count + 2 or any(line.strip() for line in lines[count + 2 :]):
        raise PreparationError("single_xyz_geometry_required")
    if any(len(line.split()) != 4 for line in lines[2 : count + 2]):
        raise PreparationError("explicit_cartesian_xyz_required")
    mol = Chem.MolFromXYZBlock(text)
    if mol is None or mol.GetNumAtoms() != count:
        raise PreparationError("invalid_xyz")
    coordinates = mol.GetConformer().GetPositions()
    if not all(math.isfinite(float(value)) for row in coordinates for value in row):
        raise PreparationError("nonfinite_coordinates")
    if any(atom.GetAtomicNum() < 1 for atom in mol.GetAtoms()):
        raise PreparationError("dummy_atoms_require_specialized_path")
    return boundary(
        {
            "atom_count": count,
            "nuclear_charge": sum(atom.GetAtomicNum() for atom in mol.GetAtoms()),
            "coordinates": "\n".join(
                f"{atom.GetSymbol()} " + " ".join(f"{float(value):.12f}" for value in row)
                for atom, row in zip(mol.GetAtoms(), coordinates, strict=True)
            ),
            "coordinate_unit": "angstrom",
            "side_effect_level": "P0_readonly",
        }
    )


def run_request(action: str, args: dict[str, Any]) -> dict[str, Any]:
    try:
        return inspect_xyz(args) if action == "inspect_xyz" else prepare_molecule(action, args)
    except Exception as exc:
        blocker = str(exc) if isinstance(exc, PreparationError) else "rdkit_bridge_exception"
        return boundary(
            {"blockers": [blocker], "error": f"{type(exc).__name__}: {exc}"}, status="BLOCK"
        )


if __name__ == "__main__":
    request = json.loads(sys.argv[1])
    response = json.dumps(run_request(request["action"], request["arguments"]), allow_nan=False)
    if len(sys.argv) == 3:
        with Path(sys.argv[2]).open("x", encoding="utf-8") as handle:
            handle.write(response)
    else:
        print(response)
