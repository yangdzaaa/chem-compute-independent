"""Bind a SMILES graph to ordered XYZ or SD candidates before rendering quantum inputs."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Iterable, Iterator
from typing import TYPE_CHECKING, Any

import numpy as np

from .molecular_analysis import identity
from .molecular_irc import _rmsd

if TYPE_CHECKING:
    from ase import Atoms
    from rdkit.Chem.rdchem import Mol


def _bonds(molecule: Mol) -> set[tuple[int, int]]:
    return {
        (
            min(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()),
            max(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()),
        )
        for bond in molecule.GetBonds()
    }


def _declared_screening(block: bytes, source: Mol) -> dict[str, Any] | None:
    """Report RDKit screening provenance only. Do not use it for populations or state."""
    if not source.HasProp("cc_rdkit_screening"):
        return None
    if len(re.findall(rb"(?m)^>[^<]*<cc_rdkit_screening>", block)) != 1:
        raise ValueError("ambiguous_sd_screening_record")
    try:
        tag = json.loads(source.GetProp("cc_rdkit_screening"))
    except (ValueError, RecursionError) as exc:
        raise ValueError("invalid_sd_screening_record") from exc
    if (not isinstance(tag, dict) or tag.get("force_field") not in ("MMFF94", "UFF")
            or any(type(tag.get(k)) is not int or tag[k] < 0 for k in ("conformer_id", "reference_conformer_id"))
            or any(type(tag.get(k)) not in (int, float) or not math.isfinite(tag[k])
                   for k in ("energy_kcal_mol", "relative_energy_kcal_mol"))
            or tag["relative_energy_kcal_mol"] < 0):
        raise ValueError("invalid_sd_screening_record")
    return {k: tag[k] for k in ("conformer_id", "reference_conformer_id", "force_field",
                                "energy_kcal_mol", "relative_energy_kcal_mol")}


def _check_frame(
    atoms: Atoms,
    order: list[int],
    molecule: Mol,
    canonical: str,
    numbers: list[int],
    charge: int,
    multiplicity: int,
    sd_record: dict[str, Any] | None = None,
) -> Atoms:
    from rdkit import Chem

    from .project_structure_io import bound_sd_record, read_sd_record

    if (
        len(atoms) != len(numbers)
        or any(type(j) is not int for j in order)
        or sorted(order) != list(range(len(numbers)))
    ):
        raise ValueError("candidate_atom_mapping_invalid")
    if bound := bound_sd_record(atoms):
        block, info = bound
        if info["coordinate_dimension"] != 3:
            raise ValueError("candidate_requires_3d_geometry")
        if info["charge"]["value"] != charge or info["spin_multiplicity"]["value"] not in (
            None,
            multiplicity,
        ):
            raise ValueError("candidate_electronic_state_mismatch")
        # Same-element permutations can change bond order and isotope ownership
        # while preserving the unlabelled distance graph.
        original = read_sd_record(block)[0]
        if sd_record is not None and (screening := _declared_screening(block, original)) is not None:
            sd_record["declared_rdkit_screening"] = screening
        source = Chem.RenumberAtoms(original, order)
        expected_graph = Chem.Mol(molecule)
        for mol in (source, expected_graph):
            # Atom IDs on equivalent hydrogens can make a mapped 3D SD
            # record appear chiral. Reassess the graph before labelling rows.
            if any(atom.GetAtomMapNum() for atom in mol.GetAtoms()):
                for atom in mol.GetAtoms():
                    atom.SetAtomMapNum(0)
                Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
            for atom in mol.GetAtoms():
                atom.SetAtomMapNum(atom.GetIdx() + 1)
        if Chem.MolToSmiles(source, isomericSmiles=True) != Chem.MolToSmiles(
            expected_graph, isomericSmiles=True
        ):
            raise ValueError("candidate_declared_graph_mismatch")
    atoms = atoms[order]
    if (
        atoms.numbers.tolist() != numbers
        or any(atoms.pbc)
        or not np.isfinite(atoms.positions).all()
    ):
        raise ValueError("candidate_atom_mapping_invalid")
    # read_xyz_record already resolves native ensemble spin into multiplicity.
    # Generic XYZ spin has no unique convention and may denote S or 2S.
    for key, expected in (
        ("charge", charge),
        ("multiplicity", multiplicity),
    ):
        declared = atoms.info.get(key, expected)
        if (
            isinstance(declared, (bool, np.bool_))
            or not isinstance(declared, (int, float, np.integer, np.floating))
            or declared != expected
        ):
            raise ValueError("candidate_electronic_state_mismatch")

    test = Chem.Mol(molecule)
    conformer = Chem.Conformer(len(numbers))
    for atom_index, xyz in enumerate(atoms.positions):
        conformer.SetAtomPosition(atom_index, xyz.tolist())
    test.AddConformer(conformer)
    check_xyz_graph(test, canonical)
    return atoms


def check_xyz_graph(molecule: Mol, canonical: str | None = None) -> None:
    """Check ordered connectivity and declared stereo before embedding can replace the input."""
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds

    measured = Chem.MolFromXYZBlock(Chem.MolToXYZBlock(molecule))
    if measured is None:
        raise ValueError("candidate_connectivity_unavailable")
    try:
        rdDetermineBonds.DetermineConnectivity(measured)
    except (RuntimeError, ValueError) as exc:
        raise ValueError("candidate_connectivity_unavailable") from exc
    if _bonds(measured) != _bonds(molecule):
        raise ValueError("candidate_connectivity_changed")

    test = Chem.Mol(molecule)
    Chem.AssignStereochemistryFrom3D(test, replaceExistingTags=True)
    if canonical is not None:
        consistent = Chem.MolToSmiles(Chem.RemoveHs(test), isomericSmiles=True) == canonical
    else:
        # Preparation permits an unspecified centre, but not its opposite
        # when the supplied SMILES already fixes the stereochemistry.
        consistent = test.HasSubstructMatch(molecule, useChirality=True)
    if not consistent:
        raise ValueError("candidate_stereochemistry_changed")


def _symmetry_alignment(
    smiles: str, masses: list[float] | None, *, frozen: tuple[tuple[int, ...], ...] = (),
) -> Callable[[list[list[float]], list[list[float]]], tuple[float, list[int]]]:
    """Compare validated conformers under proper rotations and graph automorphisms."""
    from rdkit import Chem
    from rdkit.Chem.rdMolAlign import GetBestAlignmentTransform

    molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
    # A capped permutation search can overcount an unexamined equivalent.
    # Never present its truncated result as a distinct conformation.
    limit = 4096
    matches = molecule.GetSubstructMatches(molecule, useChirality=True, uniquify=False, maxMatches=limit + 1)
    if len(matches) > limit:
        raise ValueError("conformer_symmetry_search_limit_exceeded")
    # A rotated graph can be identical but represent a different constrained
    # optimization. Preserve the set of frozen coordinates (including
    # reversal); freezing every equivalent site still permits exchange.
    frozen_orders = {*frozen, *(group[::-1] for group in frozen)}
    maps = [
        list(enumerate(match)) for match in matches
        if (masses is None or all(masses[i] == masses[j] for i, j in enumerate(match)))
        and all(tuple(match[i] for i in group) in frozen_orders for group in frozen)
    ]
    if not maps:
        raise ValueError("conformer_symmetry_maps_unavailable")

    def compare(candidate: list[list[float]], previous: list[list[float]]) -> tuple[float, list[int]]:
        molecule.RemoveAllConformers()
        for coordinates in (candidate, previous):
            frame = Chem.Conformer(len(coordinates))
            frame.SetPositions(np.asarray(coordinates, dtype=float))
            molecule.AddConformer(frame, assignId=True)
        try:
            rmsd, _, pairs = GetBestAlignmentTransform(
                molecule, molecule, prbCid=0, refCid=1, map=maps, reflect=False,
            )
        except RuntimeError as exc:
            raise ValueError("conformer_symmetry_alignment_failed") from exc
        if not math.isfinite(rmsd):
            raise ValueError("conformer_symmetry_alignment_failed")
        return float(rmsd), [j for _, j in sorted(pairs)]

    return compare


def _mass_record(raw: bytes, atoms: Atoms) -> dict[str, Any] | None:
    """Keep ExtXYZ evidence in source order, distinguishing printed defaults from overrides."""
    from decimal import Decimal

    from ase.data import atomic_masses, atomic_masses_legacy

    from .project_structure_declarations import xyz_header

    names = [name for name in atoms.arrays if name.lower() in {"mass", "masses"}]
    if not names:
        return None
    if len(names) != 1:
        raise ValueError("ambiguous_candidate_mass_columns")
    field = names[0]
    values = atoms.arrays[field]
    if (values.shape != (len(atoms),) or values.dtype.kind not in "fiu"
            or not np.isfinite(values).all() or (values <= 0).any()):
        raise ValueError("positive_candidate_masses_required")
    lines = raw.decode().splitlines()
    properties = xyz_header(lines[1])["Properties"].split(":")
    offset = 0
    for column in range(0, len(properties), 3):
        if properties[column] == field:
            break
        offset += int(properties[column + 2])
    else:
        raise ValueError("candidate_mass_column_not_found")
    distinct = []
    printed = []
    defaults = atomic_masses[atoms.numbers].tolist()
    for i, z in enumerate(atoms.numbers):
        # Use the actual token, including trailing zeros. A rounded standard
        # mass is not evidence that the user assigned a particular isotope.
        token = Decimal(lines[2 + i].split()[offset])
        printed.append(str(token))
        exponent = token.as_tuple().exponent
        if not isinstance(exponent, int):
            raise ValueError("positive_candidate_masses_required")
        half_unit = Decimal("0.5").scaleb(min(0, exponent))
        standard = [float(defaults[i])]
        if z < len(atomic_masses_legacy):
            standard.append(float(atomic_masses_legacy[z]))
        if not any(abs(Decimal(str(v)) - token) <= half_unit for v in standard if math.isfinite(v)):
            distinct.append(i)
    return dict(column=field, source_masses_dalton=values.tolist(), printed_masses=printed,
                ase_default_masses_dalton=defaults,
                nondefault_source_indices=distinct, comparison="ASE current or legacy at printed precision",
                deck_mass_transfer="none")


def candidates(
    raw: bytes, parameters: dict[str, Any], *, single_frame: bool = False, sd: bool = False,
) -> Iterator[dict[str, Any]]:
    try:
        from rdkit import Chem
    except ModuleNotFoundError as exc:
        if exc.name != "rdkit":
            raise
        # Retain per-conformer provenance, but never skip the graph check.
        raise ValueError("rdkit_required_for_conformer_geometry") from exc

    from .project_structure_io import (
        particle_columns,
        read_xyz_record,
        sd_atoms,
        sd_frame_offsets,
        xyz_frame_offsets,
    )

    mol = Chem.MolFromSmiles(parameters["smiles"])
    if mol is None or not mol.GetNumAtoms():
        raise ValueError("invalid_smiles")
    if any(str(s.specified) == "Unspecified" for s in Chem.FindPotentialStereo(mol)):
        raise ValueError("explicit_stereochemistry_required")
    canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
    mol = Chem.AddHs(mol)
    z = [a.GetAtomicNum() for a in mol.GetAtoms()]
    q, m = parameters["charge"], parameters["multiplicity"]
    if (
        type(q) is not int
        or q != Chem.GetFormalCharge(mol)
        or type(m) is not int
        or not 1 <= m <= sum(z) - q + 1
        or (sum(z) - q - m + 1) % 2
    ):
        raise ValueError("smiles_charge_or_multiplicity_mismatch")
    threshold = None if single_frame else parameters["rmsd_angstrom"]
    if not single_frame and (
        threshold is None or type(threshold) not in (int, float) or not math.isfinite(threshold) or threshold <= 0
    ):
        raise ValueError("positive_rmsd_required")
    symmetry = parameters.get("symmetry_aware", False)
    if type(symmetry) is not bool:
        raise ValueError("symmetry_aware_requires_boolean")
    if symmetry and any(a.GetAtomMapNum() or a.GetIsotope() for a in mol.GetAtoms()):
        raise ValueError("symmetry_review_requires_unlabelled_atoms")
    align = None
    kept: list[tuple[str, int, list[list[float]]]] = []
    maps = parameters.get("atom_maps")
    degeneracies = parameters.get("degeneracies")
    skip_invalid = parameters.get("skip_invalid_frames", False)
    if type(skip_invalid) is not bool:
        raise ValueError("skip_invalid_frames_requires_boolean")
    count = 0
    offsets = sd_frame_offsets if sd else xyz_frame_offsets
    for i, (start, end) in enumerate(offsets(raw)):
        if single_frame and i:
            raise ValueError("one_optimized_geometry_required")
        count += 1
        if maps is not None and i >= len(maps):
            raise ValueError("per_frame_metadata_count_mismatch")
        if degeneracies is not None and (
            i >= len(degeneracies) or type(degeneracies[i]) is not int or degeneracies[i] < 1
        ):
            raise ValueError("positive_degeneracy_per_frame_required")
        order = list(range(len(z))) if maps is None else maps[i]
        mass_record = None
        try:
            if sd:
                atoms, metadata = sd_atoms(raw[start:end], 0)
                if metadata["coordinate_dimension"] != 3:
                    raise ValueError("candidate_requires_3d_geometry")
                if metadata["unrepresented_hydrogen_count"]:
                    raise ValueError("candidate_requires_explicit_hydrogen_coordinates")
                if "sd_spin" in metadata and metadata["spin_multiplicity"]["value"] is None:
                    raise ValueError("candidate_sd_spin_without_multiplicity")
                if any(a["isotope"] for a in metadata["atom_properties"]):
                    raise ValueError("candidate_deck_cannot_preserve_sd_isotopes")
            else:
                atoms, metadata = read_xyz_record(raw[start:end], 0)
                mass_record = _mass_record(raw[start:end], atoms)
            # Parent row numbers are provenance, not persistent labels.
            # Keep both in raw file order; only atom_maps chooses the deck order.
            columns = particle_columns(atoms)
            if symmetry and (
                "id" in columns or "atom_id" in columns
                or (mass_record is not None and mass_record["nondefault_source_indices"])
                or any(a.get("atom_map_number") or a.get("isotope") for a in metadata.get("atom_properties", []))
            ):
                raise ValueError("symmetry_review_requires_unlabelled_atoms")
            atoms = _check_frame(atoms, order, mol, canonical, z, q, m, metadata if sd else None)
        except (TypeError, ValueError) as exc:
            if not skip_invalid:
                raise
            yield dict(frame_index=i, status="blocked", reason=str(exc))
            continue
        coords = atoms.positions.tolist()
        candidate_id = identity([canonical, q, m, z, coords])
        row: dict[str, Any] = dict(
            frame_index=i,
            atom_map=order,
            degeneracy=degeneracies[i] if degeneracies is not None else None,
            candidate_id=candidate_id,
            smiles=canonical,
            atomnos=z,
            charge=q,
            multiplicity=m,
        )
        if columns:
            row["source_atom_columns"] = columns
        if mass_record is not None:
            row["mass_record"] = mass_record
        if sd:
            # The original CTAB and any parent mapping stay in SD record order.
            # atom_map indexes these atoms in the generated deck's order.
            row["frame_sha256"] = hashlib.sha256(raw[start:end]).hexdigest()
            row["sd_record"] = {
                k: metadata[k] for k in (
                    "canonical_smiles", "charge", "spin_multiplicity", "coordinate_dimension", "declared_parent",
                    "declared_rdkit_screening",
                ) if k in metadata
            }
            row["sd_record"]["atom_map_numbers"] = [a["atom_map_number"] for a in metadata["atom_properties"]]
        if "declared_native_frame" in metadata:
            row["declared_native_frame"] = metadata["declared_native_frame"]
        for previous, previous_frame, other in kept:
            if symmetry:
                if align is None:
                    frozen: tuple[tuple[int, ...], ...] = ()
                    # Explicit selections already name the frames to write;
                    # keep their pre-constraint review inventory unchanged.
                    if "selection" not in parameters and {"freeze_coordinates", "modredundant"} & parameters.keys():
                        frozen = tuple(tuple(group) for group in _freeze_groups(parameters, len(z)))
                    align = _symmetry_alignment(parameters["smiles"], None, frozen=frozen)
                distance, permutation = align(coords, other)
            else:
                distance = 0.0 if candidate_id == previous else _rmsd(z, coords, other)
            if threshold is not None and distance < threshold:
                if symmetry:
                    row["duplicate_atom_map"] = permutation
                row["rmsd_angstrom"] = distance
                row["duplicate_of"] = previous
                row["duplicate_of_frame_index"] = previous_frame
                break
        else:
            kept.append((candidate_id, i, coords))
            row["coordinates"] = "\n".join(
                f"{s} {x:.10f} {y:.10f} {v:.10f}"
                for s, (x, y, v) in zip(atoms.symbols, coords, strict=True)
            )
        yield row
    if not count:
        raise ValueError("no_candidates")
    if any(v is not None and len(v) != count for v in (maps, degeneracies)):
        raise ValueError("per_frame_metadata_count_mismatch")


# Unlabelled native search energies have no safe default unit. Only the user
# can say which convention produced a supplied XYZ file. No Boltzmann weights
# or statistical degeneracies are inferred here.
_ENERGY_LINE = re.compile(
    r"(?:energy:\s*)?(?P<value>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?)"
    r"(?:\s+(?P<unit>Eh|hartree|eV|kcal/mol|kJ/mol))?"
    r"(?:\s+(?:gnorm|xtb):\s*[^\r\n]+)?",
    re.I,
)


def _screening_energy(comment: str, unit: str) -> dict[str, Any]:
    match = _ENERGY_LINE.fullmatch(comment.strip())
    if not match or len(re.findall(r"(?i)\benergy:", comment)) > 1:
        raise ValueError("unrecognized_native_screening_energy")
    token = match["value"]
    value = float(re.sub(r"[dD]", "E", token))
    if not math.isfinite(value):
        raise ValueError("invalid_native_screening_energy")
    printed = match["unit"]
    if printed and {"eh": "hartree"}.get(printed.casefold(), printed.casefold()) != unit.casefold():
        raise ValueError("native_screening_energy_unit_mismatch")
    return {"value": value, "printed": token, "unit": unit, "unit_source": "printed" if printed else "caller"}


def _representative_indices(indices: Any, unique: dict[int, dict[str, Any]]) -> list[int]:
    if (
        not isinstance(indices, list)
        or not indices
        or any(type(i) is not int or i not in unique for i in indices)
        or len(set(indices)) != len(indices)
    ):
        raise ValueError("distinct_reviewed_representatives_required")
    return indices


def verify_template_graph(
    atoms: Iterable[tuple[str, list[float]]], settings: dict[str, Any]
) -> None:
    """Preserve connectivity, not just element sequence, for indexed input directives."""
    rows = [symbol + " " + " ".join(map(str, position)) for symbol, position in atoms]
    xyz = "\n".join([str(len(rows)), "template", *rows, ""])
    list(
        candidates(
            xyz.encode(),
            {key: settings[key] for key in ("smiles", "charge", "multiplicity")},
            single_frame=True,
        )
    )


def deck_positions(row: dict[str, Any]) -> list[list[float]]:
    return [list(map(float, line.split()[1:])) for line in row["coordinates"].splitlines()]


def _native_freezes(raw: Any) -> list[list[int]]:
    """Accept only one-based, freeze-at-current-value Gaussian directives."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("candidate_modredundant_freezes_only")
    result = []
    for line in raw.strip().splitlines():
        fields = line.upper().split()
        if (
            not fields
            or fields[-1] != "F"
            or len(fields) != {"B": 4, "A": 5, "D": 6}.get(fields[0])
            or not all(re.fullmatch("[0-9]+", field) for field in fields[1:-1])
        ):
            raise ValueError("candidate_modredundant_freezes_only")
        result.append([int(field) - 1 for field in fields[1:-1]])
    return result


def _freeze_groups(parameters: dict[str, Any], count: int) -> list[list[int]]:
    requested = (
        _native_freezes(parameters["modredundant"])
        if "modredundant" in parameters
        else parameters["freeze_coordinates"]
    )
    if not isinstance(requested, list) or not requested:
        raise ValueError("candidate_freeze_coordinates_required")
    for atoms in requested:
        if not isinstance(atoms, list) or any(type(i) is not int for i in atoms):
            raise ValueError("candidate_freeze_requires_atom_indices")
        if any(i < 0 or i >= count for i in atoms):
            raise ValueError("coordinate_atom_index_out_of_range")
    return requested


def frozen_coordinates(row: dict[str, Any], parameters: dict[str, Any]) -> list[dict[str, Any]]:
    """Map deck atom indices to the original source for each individual candidate."""
    from .molecular_analysis import trajectory

    requested = _freeze_groups(parameters, len(row["atomnos"]))
    doc = {
        "analysis_id": row["candidate_id"],
        "data": {"atomnos": row["atomnos"], "atomcoords": [deck_positions(row)]},
    }
    seen: set[tuple[int, ...]] = set()
    records = []
    for atoms in requested:
        measured = trajectory(doc, coordinate=atoms)
        value = measured["frames"][0]["coordinate"]
        if value is None or not math.isfinite(value) or (len(atoms) == 3 and value in (0, 180)):
            raise ValueError("undefined_candidate_freeze")
        key = min(tuple(atoms), tuple(reversed(atoms)))
        if key in seen:
            raise ValueError("duplicate_candidate_freeze")
        seen.add(key)
        indices = [row["atom_map"][i] for i in atoms]
        records.append(
            dict(
                kind={2: "B", 3: "A", 4: "D"}[len(atoms)],
                deck_atom_indices=atoms,
                source_atom_indices=indices,
                value=value,
                unit=measured["coordinate_unit"],
            )
        )
        if columns := row.get("source_atom_columns"):
            records[-1]["source_atom_columns"] = {
                key: [values[i] for i in indices] for key, values in columns.items()
            }
    return records


def _preview_scene(
    rows: list[dict[str, Any]],
    options: dict[str, Any],
    smiles: str,
    path: str | None,
    digest: str,
    revision: str,
) -> dict[str, Any]:
    """Use the reviewed deck atom order and graph; do not infer bonds or a path between frames."""
    from rdkit import Chem

    from .molecular_analysis import trajectory
    from .molecular_scene import MolecularScene, SceneAtomStyle

    coordinate = options.get("coordinate")
    if coordinate is not None and (
        not isinstance(coordinate, list) or any(type(i) is not int for i in coordinate)
    ):
        raise ValueError("coordinate_requires_two_three_or_four_distinct_atom_indices")
    first = rows[0]
    frames = [deck_positions(row) for row in rows]
    measured = trajectory(
        {"analysis_id": revision, "data": {"atomnos": first["atomnos"], "atomcoords": frames}},
        coordinate=coordinate,
    )
    molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
    sources = []
    for i, row in enumerate(rows):
        value = measured["frames"][i]["coordinate"]
        if coordinate and (value is None or not math.isfinite(value)):
            raise ValueError("undefined_conformer_coordinate:" + str(row["frame_index"]))
        row["scene_index"] = i
        sources.append(
            {
                **{
                    k: row[k]
                    for k in (
                        "frame_index",
                        "frame_sha256",
                        "candidate_id",
                        "atom_map",
                        "source_atom_columns",
                        "screening_energy",
                        "declared_native_frame",
                        "mass_record",
                        "sd_record",
                        "degeneracy",
                    )
                    if k in row
                },
                "coordinate": value,
            }
        )
    labels = {i: molecule.GetAtomWithIdx(i).GetSymbol() + str(i) for i in coordinate or []}
    scene = MolecularScene(
        scene_id=identity(["candidate-scene-v1", revision, options, path]),
        title="Conformer candidates (not a trajectory)",
        atomnos=first["atomnos"],
        frames=frames,
        bonds=sorted(_bonds(molecule)),
        measurements=[coordinate] if coordinate else [],
        atoms=SceneAtomStyle(labels=labels, selected_atoms=coordinate or []),
        source=dict(
            source_path=path,
            source_sha256=digest,
            review_sha256=revision,
            frame_sources=sources,
            coordinate_unit=measured["coordinate_unit"],
            coordinate_atoms=coordinate,
            length_unit="angstrom",
            smiles=smiles,
            charge=first["charge"],
            multiplicity=first["multiplicity"],
        ),
    )
    return scene.model_dump(mode="json")


def conformer_scene_xyz(
    document: dict[str, Any], indices: list[int], *, extended: bool, mode_extrema: bool = False,
    candidate_origin: dict[str, Any] | None = None,
) -> tuple[bytes, list[dict[str, Any]], dict[str, Any]]:
    """Keep displayed coordinates, state, and parent order; never apply an atom map twice."""
    from ase.data import chemical_symbols

    from .molecular_scene import MolecularScene
    from .project_structure_io import particle_properties, read_xyz_record

    scene = MolecularScene.model_validate(document)
    origin = candidate_origin or scene.source
    if mode_extrema:
        binding = origin["mode_binding"]
        charge, multiplicity = binding["state"]
        frame_record = {"atom_map": binding["atom_map"], "frame_index": origin["frame_index"]}
        motion = origin.get("mode_motion", {}).get("atoms", [])
        if extended and any(item.get("mass_dalton") is not None for item in motion):
            if len(motion) != len(scene.atomnos) or any(item.get("mass_dalton") is None for item in motion):
                raise ValueError("incomplete_mode_atomic_masses")
            source_masses = [0.] * len(motion)
            for atom, j in zip(motion, binding["atom_map"], strict=True):
                source_masses[j] = atom["mass_dalton"]
            frame_record["mass_record"] = {"source_masses_dalton": source_masses}
        origin = {**origin, "source_sha256": binding["sha256"], "charge": charge, "multiplicity": multiplicity,
                  "frame_sources": [frame_record] * len(scene.frames)}
    records = origin["frame_sources"]
    charge, multiplicity = origin["charge"], origin["multiplicity"]
    digest = origin["source_sha256"]
    if (not isinstance(records, list) or len(records) != len(scene.frames)
            or type(charge) is not int or type(multiplicity) is not int
            or not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest)):
        raise ValueError("conformer_scene_origin_invalid")
    images = []
    origins = []
    scene_digest = scene.identity()
    for index in indices:
        positions = scene.frames[index]
        record = records[index]
        order = record["atom_map"]
        frame = record["frame_index"]
        if (type(frame) is not int or frame < 0 or not isinstance(order, list)
                or any(type(i) is not int for i in order) or sorted(order) != list(range(len(positions)))):
            raise ValueError("conformer_scene_parent_mapping_invalid")
        mass_record = record.get("mass_record", {}) if extended else {}
        masses = mass_record.get("source_masses_dalton")
        printed = mass_record.get("printed_masses", masses) or []
        properties = "species:S:1:pos:R:3" + (":source_index:I:1" if extended else "")
        if masses is not None:
            if not isinstance(printed, list) or len(printed) != len(scene.atomnos) or any(
                len(str(v).split()) != 1 or not math.isfinite(float(v)) or float(v) <= 0 for v in printed
            ):
                raise ValueError("invalid_scene_atomic_masses")
            properties += ":masses:R:1"
        declared = record.get("source_atom_columns", {})
        if not isinstance(declared, dict):
            raise ValueError("invalid_scene_particle_columns")
        columns = particle_properties(declared, len(order))
        labels = {k: [values[i] for i in order] for k, values in columns.items()
                  if extended and k in ("id", "atom_id")}
        for key, values in labels.items():
            if any(len(str(v).split()) != 1 or str(v).strip() != str(v) for v in values):
                raise ValueError("invalid_scene_particle_label")
            properties += f":{key}:{'I' if type(values[0]) is int else 'S'}:1"
        header = (
            f'Properties={properties} pbc="F F F" charge={charge} multiplicity={multiplicity} '
            f'cc_scene_sha256=sha256:{scene_digest} cc_scene_index={index} '
            f'cc_parent_sha256=sha256:{digest} cc_parent_frame_index={frame}'
        )
        if candidate_origin is not None:
            header += f' cc_parent_segment_index={origin["segment_index"]}'
            if origin.get("source_role") == "single_point":
                header += ' cc_geometry=single_point cc_state_source=printed_single_point_segment'
            elif "scan_point" in origin:
                header += (f' cc_geometry=trial cc_parent_scan_point={origin["scan_point"]}'
                           f' cc_parent_energy_hartree={origin["energy_hartree"]}'
                           ' cc_state_source=printed_relaxed_scan_segment')
            else:
                header += ' cc_geometry=trial cc_state_source=printed_optimization_segment'
        displacement = {}
        if mode_extrema:
            signed = origin["amplitude_angstrom"] * (1 if index == indices[0] else -1)
            displacement = {
                "mode_index": origin["mode_index"], "frequency_cm1": origin["frequency_cm1"],
                "signed_amplitude_angstrom": signed, "interpretation": "trial_displacement_not_trajectory",
                "mode_binding": binding,
            }
            header += f' cc_mode_index={origin["mode_index"]} cc_signed_amplitude_angstrom={signed}'
        if not extended:
            header += ' cc_parent_indices="' + " ".join(map(str, order)) + '"'
        if "declared_native_frame" in record:
            native = record["declared_native_frame"]
            ensemble, native_index = native["ensemble_sha256"], native["frame_index"]
            if not re.fullmatch("[a-fA-F0-9]{64}", ensemble) or type(native_index) is not int or native_index < 0:
                raise ValueError("invalid_native_frame_identity")
            header += f" native_ensemble_sha256=sha256:{ensemble} native_frame_index={native_index}"
        lines = [str(len(positions)), header]
        for site, (z, xyz, parent) in enumerate(zip(scene.atomnos, positions, order, strict=True)):
            # ASE's extxyz writer defaults to eight decimals, which can
            # change the identity of ten-decimal candidate input coordinates.
            suffix = f" {parent}" if extended else ""
            if masses is not None:
                suffix += f" {str(printed[parent]).strip()}"
            for values in labels.values():
                suffix += f" {values[site]}"
            lines.append(chemical_symbols[z] + " " + " ".join(map(str, xyz)) + suffix)
        image = ("\n".join(lines) + "\n").encode()
        restored, _ = read_xyz_record(image, 0)
        if (restored.numbers.tolist() != scene.atomnos or restored.positions.tolist() != positions
                or restored.info.get("charge") != charge or restored.info.get("multiplicity") != multiplicity
                or (masses is not None and restored.get_masses().tolist() != [masses[i] for i in order])
                or any(restored.arrays[k].tolist() != v for k, v in labels.items())
                or (extended and restored.arrays["source_index"].tolist() != order)):
            raise ValueError("conformer_scene_xyz_round_trip_mismatch")
        images.append(image)
        origins.append({
            "scene_sha256": scene_digest, "scene_index": index, "frame_index": frame, "atom_map": order,
            **({"source_atom_columns": columns} if columns else {}),
            "source_sha256": digest, **displacement, **{k: origin[k] for k in (
                "analysis_id", "case_id", "species", "temperature_k"
            ) if k in origin},
        })
    parameters = {key: origin[key] for key in (
        "smiles", "charge", "multiplicity", "rmsd_angstrom", "symmetry_aware"
    ) if key in origin}
    return b"".join(images), origins, parameters


def _mirror_review(rows: list[dict[str, Any]], parameters: dict[str, Any], environment: str) -> dict[str, Any]:
    """A separate improper fit is evidence about a pair, never a deduplication operation."""
    if len(rows) != 2 or not parameters.get("symmetry_aware"):
        raise ValueError("mirror_review_requires_two_symmetry_reviewed_representatives")
    if environment not in ("isolated_gas", "achiral_isotropic", "chiral_or_external_field", "unknown"):
        raise ValueError("unknown_mirror_environment")
    left, right = map(deck_positions, rows)
    align = _symmetry_alignment(parameters["smiles"], None)
    proper, proper_map = align(left, right)
    # Every 3D improper isometry factors into inversion and a proper rotation.
    # Use exactly the same graph automorphisms; do not mutate the input decks.
    improper, improper_map = align((-np.asarray(left)).tolist(), right)
    threshold = parameters["rmsd_angstrom"]
    candidate = improper < threshold <= proper
    symmetric = environment in ("isolated_gas", "achiral_isotropic")
    return dict(
        frame_indices=[r["frame_index"] for r in rows], environment=environment,
        proper_rmsd_angstrom=proper, improper_rmsd_angstrom=improper,
        proper_left_to_right=proper_map, improper_left_to_right=improper_map,
        threshold_angstrom=threshold, mirror_candidate=candidate,
        energy_equivalence_inferred=False, degeneracy_inferred=False,
        next_action=(
            "Check parity invariance of the full model, final minima and observable before reusing a scalar "
            "result by symmetry. A reflected start is not a second converged calculation."
            if candidate and symmetric else
            "Keep separate; review the environment and both minima before assuming equivalence."
        ),
    )


def reviewed_candidates(
    raw: bytes,
    digest: str,
    parameters: dict[str, Any],
    *,
    sd: bool = False,
    source_path: str | None = None,
    pyscf_starts: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Pin selection to the physical frames and the exact reviewed candidate inventory."""
    from .project_structure_io import sd_frame_offsets, xyz_frame_offsets

    preview = parameters.get("review_only", False)
    if type(preview) is not bool or (preview and "selection" in parameters):
        raise ValueError("review_only_boolean_or_selection_required")
    if not preview and "selection" not in parameters:
        raise ValueError("review_candidates_before_selection")
    unit = parameters.get("screening_energy_unit")
    if "screening_energy_unit" in parameters and unit not in ("hartree", "eV", "kJ/mol", "kcal/mol"):
        raise ValueError("explicit_native_screening_energy_unit_required")
    if sd and unit is not None:
        raise ValueError("screening_energy_requires_xyz_comment")
    rows = list(candidates(raw, parameters, sd=sd))
    unique: dict[int, dict[str, Any]] = {}
    native: set[tuple[str, int]] = set()
    offsets = sd_frame_offsets if sd else xyz_frame_offsets
    for row, (start, end) in zip(rows, offsets(raw), strict=True):
        frame = raw[start:end]
        row["frame_sha256"] = hashlib.sha256(frame).hexdigest()
        if row.get("status") == "blocked":
            continue
        if unit is not None:
            row["screening_energy"] = _screening_energy(frame.split(b"\n", 2)[1].decode(), unit)
        if origin := row.get("declared_native_frame"):
            key = (origin["ensemble_sha256"], origin["frame_index"])
            if key in native:
                raise ValueError("duplicate_declared_native_frame")
            native.add(key)
        if "duplicate_of" not in row:
            unique[row["frame_index"]] = row
    mode = ["graph_symmetry_v1"] if parameters.get("symmetry_aware") else []
    # The raw labels are already pinned by digest and each frame hash.
    # Keep selections reviewed before those columns were displayed valid.
    inventory = [
        {k: v for k, v in row.items() if k != "source_atom_columns"} if "source_atom_columns" in row else row
        for row in rows
    ]
    revision = identity([digest, parameters["rmsd_angstrom"], inventory, *mode])
    selection = {"review_sha256": revision, "frame_indices": list(unique)}
    metadata = {"selection": selection, "frame_count": len(rows), "review_only": preview}
    if preview:
        if "preview_scene" in parameters:
            options = parameters["preview_scene"]
            if not isinstance(options, dict) or options.keys() - {"coordinate", "frame_indices", "mirror_environment"}:
                raise ValueError("invalid_conformer_scene_options")
            shown = _representative_indices(options.get("frame_indices", list(unique)), unique)
            representatives = [unique[i] for i in shown]
            if "mirror_environment" in options:
                metadata["mirror_review"] = _mirror_review(representatives, parameters, options["mirror_environment"])
            scene = _preview_scene(
                representatives, options, parameters["smiles"], source_path, digest, revision,
            )
            scene["source"].update(
                rmsd_angstrom=parameters["rmsd_angstrom"], symmetry_aware=parameters.get("symmetry_aware", False),
            )
            metadata["scene"] = scene
            selection["frame_indices"] = shown
        if pyscf_starts:
            for index in selection["frame_indices"]:
                row = unique[index]
                if row.get("mass_record", {}).get("nondefault_source_indices"):
                    continue
                symbols = [line.split()[0] for line in row["coordinates"].splitlines()]
                row["pyscf_start"] = dict(
                    atom=[[s, xyz] for s, xyz in zip(symbols, deck_positions(row), strict=True)],
                    unit="Angstrom", charge=row["charge"], spin=row["multiplicity"] - 1,
                )
        for row in rows:
            row.pop("coordinates", None)
        return rows, metadata

    request = parameters["selection"]
    if not isinstance(request, dict) or request.get("review_sha256") != revision:
        raise ValueError("candidate_review_revision_mismatch")
    indices = _representative_indices(request.get("frame_indices"), unique)
    selection["frame_indices"] = indices
    return [unique[i] for i in indices], metadata
