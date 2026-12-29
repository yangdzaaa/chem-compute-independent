"""Shared ASE-backed XYZ container IO for injected engine adapters."""

from __future__ import annotations

import base64
import io
import json
import re
from collections.abc import Callable, Iterator, Mapping
from hashlib import sha256
from typing import TYPE_CHECKING, Any, cast

from chem_compute_core.project_constraints import (
    apply_geometry_constraints,
    constraints_from_ase,
    target_constraints,
)
from chem_compute_core.project_scientific import (
    ScientificEditError,
    checked_geometry,
    require_fixed_sites,
    same_geometry,
    source_site_ids,
    structure_capabilities,
    structure_dto,
)

if TYPE_CHECKING:
    from ase import Atoms
    from rdkit.Chem.rdchem import Mol

# ASE moves standard results to SinglePointCalculator, but leaves the named
# reference labels emitted by mace_label_extxyz in arrays and info.
XYZ_RESULT_KEYS = frozenset({
    "ref_energy", "ref_forces", "ref_stress", "ref_virials", "label_digest", "mlp_energy_ev",
})


def selected_frame(count: int, frame: int | None, reason: str) -> int:
    if not count:
        raise ValueError("structure_has_no_frames")
    if frame is None:
        if count != 1:
            raise ValueError(reason)
        return 0
    if type(frame) is not int or not -count <= frame < count:
        raise ValueError("structure_frame_out_of_range")
    return frame % count


def read_sd_record(content: bytes, frame: int | None = None) -> tuple[Mol, bytes, int, int]:
    """Select the physical record before parsing so invalid entries cannot shift indices."""
    import numpy as np
    from rdkit import Chem

    ends = [m.end() for m in re.finditer(rb"(?m)^\$\$\$\$[ \t]*\r?(?:\n|$)", content)]
    if content[ends[-1] if ends else 0 :].strip():
        ends.append(len(content))
    index = selected_frame(len(ends), frame, "single_molecule_input_required")
    block = content[ends[index - 1] if index else 0 : ends[index]]
    supplier = Chem.ForwardSDMolSupplier(io.BytesIO(block), removeHs=False, strictParsing=True)
    mol = next(supplier, None)
    if (
        mol is None
        or not mol.GetNumAtoms()
        or mol.GetNumConformers() != 1
        or not np.isfinite(mol.GetConformer().GetPositions()).all()
    ):
        raise ValueError("invalid_molecular_geometry")
    return mol, block, index, len(ends)


def _conformer_parent(mol: Mol) -> dict[str, Any]:
    """Read the RDKit preparation receipt as a declaration, not proof of the parent."""
    if not all(mol.HasProp(k) for k in ("source_sha256", "source_frame", "output_to_source")):
        return {}
    digest = mol.GetProp("source_sha256")
    frame = int(mol.GetProp("source_frame"))
    rows = json.loads(mol.GetProp("output_to_source"))
    if (
        not re.fullmatch("[0-9a-f]{64}", digest)
        or frame < 0
        or not isinstance(rows, list)
        or len(rows) != mol.GetNumAtoms()
    ):
        raise ValueError("invalid_conformer_parent_mapping")
    assigned: set[int] = set()
    for atom, row in zip(mol.GetAtoms(), rows, strict=True):
        if row is None and atom.GetAtomicNum() == 1:
            continue
        if type(row) is not int or row < 0 or row in assigned:
            raise ValueError("invalid_conformer_parent_mapping")
        assigned.add(row)
    parent = {"source_sha256": digest, "frame": frame, "output_to_source": rows}
    if mol.HasProp("source_component_index"):
        component = int(mol.GetProp("source_component_index"))
        if component < 0:
            raise ValueError("invalid_conformer_parent_mapping")
        parent["component_index"] = component
    return {"declared_parent": parent}


def sd_identity(mol: Mol) -> dict[str, Any]:
    """Keep CTAB bond direction, explicit atoms and SD declarations distinct."""
    from rdkit import Chem

    charge = Chem.GetFormalCharge(mol)
    if mol.HasProp("charge") and int(mol.GetProp("charge")) != charge:
        raise ValueError("declared_charge_disagrees_with_graph")
    spin = int(mol.GetProp("multiplicity")) if mol.HasProp("multiplicity") else None
    if spin is not None and spin < 1:
        raise ValueError("invalid_multiplicity")
    donors = None
    if mol.HasProp("donor_idx0"):
        donors = [int(x) for x in mol.GetProp("donor_idx0").split(",")]
        if len(set(donors)) != len(donors) or any(i < 0 or i >= mol.GetNumAtoms() for i in donors):
            raise ValueError("invalid_donor_idx0")
    return {
        **_conformer_parent(mol),
        "coordinate_dimension": 3 if mol.GetConformer().Is3D() else 2,
        "component_count": len(Chem.GetMolFrags(mol)),
        "unrepresented_hydrogen_count": sum(a.GetTotalNumHs() for a in mol.GetAtoms()),
        "canonical_smiles": Chem.MolToSmiles(mol, isomericSmiles=True),
        "donor_idx0": donors,
        "charge": {"value": charge, "presence": "formal_charge_sum"},
        "spin_multiplicity": {"value": spin, "presence": "declared" if spin else "unknown"},
        "atom_properties": [
            {
                "isotope": a.GetIsotope(),
                "formal_charge": a.GetFormalCharge(),
                "atom_map_number": a.GetAtomMapNum(),
                "chiral_tag": str(a.GetChiralTag()),
                "radical_electrons": a.GetNumRadicalElectrons(),
            }
            for a in mol.GetAtoms()
        ],
        "declared_bonds": [
            {
                "source_index_i": b.GetBeginAtomIdx(),
                "source_index_j": b.GetEndAtomIdx(),
                "bond_type": str(b.GetBondType()),
                "bond_order": b.GetBondTypeAsDouble(),
                "stereo": str(b.GetStereo()),
                "stereo_atoms": list(b.GetStereoAtoms()),
            }
            for b in mol.GetBonds()
        ],
    }


def sd_atoms(content: bytes, frame: int | None) -> tuple[Atoms, dict[str, Any]]:
    """Bind the selected record, not the entire library, to a lossless ExtXYZ carrier."""
    import numpy as np
    from ase import Atoms

    mol, block, index, count = read_sd_record(content, frame)
    identity = sd_identity(mol)
    atoms = Atoms(
        numbers=[a.GetAtomicNum() for a in mol.GetAtoms()],
        positions=mol.GetConformer().GetPositions(),
    )
    atoms.arrays["cc_source_index"] = np.arange(len(atoms))
    # A trailing '=' makes ASE join the next ExtXYZ key to this value.
    atoms.info.update(
        cc_sd_record="b64:" + base64.b64encode(block).decode("ascii").rstrip("="),
        cc_sd_digest="sha256:" + sha256(block).hexdigest(),
        cc_sd_frame=index,
        cc_sd_count=count,
        cc_sd_source="sha256:" + sha256(content).hexdigest(),
    )
    return atoms, dict(identity, frame_index=index, frame_count=count)


def bound_sd_record(atoms: Atoms) -> tuple[bytes, dict[str, Any]] | None:
    import numpy as np

    if "cc_sd_record" not in atoms.info:
        if any(key.startswith("cc_sd_") for key in atoms.info) or "cc_source_index" in atoms.arrays:
            raise ValueError("missing_bound_sd_record")
        return None
    frame = atoms.info.get("cc_sd_frame")
    count = atoms.info.get("cc_sd_count")
    if (
        not isinstance(frame, (int, np.integer))
        or not isinstance(count, (int, np.integer))
        or isinstance(frame, bool)
        or isinstance(count, bool)
        or not 0 <= frame < count
        or not re.fullmatch("sha256:[a-f0-9]{64}", str(atoms.info.get("cc_sd_source")))
    ):
        raise ValueError("invalid_bound_sd_origin")
    encoded = atoms.info["cc_sd_record"]
    if not isinstance(encoded, str) or not encoded.startswith("b64:"):
        raise ValueError("invalid_bound_sd_record")
    block = base64.b64decode(encoded[4:] + "=" * (-len(encoded) % 4), validate=True)
    mol, selected, _, _ = read_sd_record(block)
    if (
        selected != block
        or "sha256:" + sha256(block).hexdigest() != atoms.info.get("cc_sd_digest")
        or atoms.pbc.any()
        or atoms.cell.any()
        or atoms.constraints
        or "cc_source_index" not in atoms.arrays
        or not np.array_equal(atoms.arrays["cc_source_index"], np.arange(len(atoms)))
        or atoms.numbers.tolist() != [a.GetAtomicNum() for a in mol.GetAtoms()]
        or not np.allclose(atoms.positions, mol.GetConformer().GetPositions(), rtol=0, atol=6e-9)
    ):
        raise ValueError("bound_sd_record_geometry_or_mapping_changed")
    return block, sd_identity(mol)


def xyz_frame_offsets(content: bytes) -> Iterator[tuple[int, int]]:
    """Index physical frames without interpreting unselected arrays or losing blank separators."""
    stream = io.BytesIO(content)
    while True:
        start = stream.tell()
        line = stream.readline()
        if not line:
            break
        if not line.strip():
            continue
        count = int(line)
        if count < 1 or count > len(content) or not stream.readline():
            raise ValueError("invalid XYZ atom count or truncated frame")
        for _ in range(count):
            if not stream.readline().strip():
                raise ValueError("truncated XYZ frame")
        end = stream.tell()
        while stream.readline().lstrip().startswith(b"VEC"):
            end = stream.tell()
        stream.seek(end)
        yield start, end


def _xyz_block(content: bytes, frame: int | None) -> tuple[bytes, int, int]:
    offsets = list(xyz_frame_offsets(content))
    index = selected_frame(len(offsets), frame, "select a single XYZ frame with frame")
    start, end = offsets[index]
    return content[start:end], index, len(offsets)


def _check_xyz_columns(lines: list[str]) -> bool:
    """ASE can supply zero positions or discard trailing fields. Require the actual geometry."""
    from ase.io.extxyz import key_val_str_to_dict

    parse_header: Callable[[str], dict[str, object]] = key_val_str_to_dict
    header = parse_header(lines[1])
    properties = header.get("Properties", "species:S:1:pos:R:3")
    columns = str(properties).split(":")
    if len(columns) % 3:
        raise ValueError("invalid_extxyz_properties")
    offsets: dict[str, int] = {}
    width = 0
    for name, size in zip(columns[::3], columns[2::3], strict=True):
        name = {"species": "symbols", "Z": "numbers", "pos": "positions"}.get(name, name)
        n = int(size)
        if (
            name in offsets
            or n < 1
            or (name in {"symbols", "numbers"} and n != 1)
            or (name == "positions" and n != 3)
        ):
            raise ValueError("invalid_extxyz_properties")
        offsets[name] = width
        width += n
    if "positions" not in offsets or not {"numbers", "symbols"}.intersection(offsets):
        raise ValueError("xyz_elements_and_positions_required")
    for line in lines[2 : 2 + int(lines[0])]:
        values = line.split()
        if len(values) != width:
            raise ValueError("xyz_column_count_mismatch")
        if "numbers" in offsets and "symbols" in offsets:
            from ase.data import atomic_numbers

            if atomic_numbers.get(values[offsets["symbols"]].capitalize()) != int(
                values[offsets["numbers"]]
            ):
                raise ValueError("extxyz_species_number_mismatch")
    return "Properties" in header


def read_xyz_record(content: bytes, frame: int | None) -> tuple[Atoms, dict[str, Any]]:
    import numpy as np
    from ase.io import read

    try:
        block, index, count = _xyz_block(content, frame)
        text = block.decode()
        extended = _check_xyz_columns(text.splitlines())
        atoms = read(io.StringIO(text), format="extxyz")
        if isinstance(atoms, list):
            raise ValueError("select a single XYZ frame with frame")
        if (
            not len(atoms)
            or not np.isfinite(atoms.positions).all()
            or not np.isfinite(atoms.cell).all()
        ):
            raise ValueError("empty or non-finite structure")
        if (
            atoms.pbc.any()
            and np.linalg.matrix_rank(atoms.cell.array[atoms.pbc]) != atoms.pbc.sum()
        ):
            raise ValueError("periodic_axes_require_independent_lattice_vectors")
        metadata: dict[str, Any] = {"frame_index": index, "frame_count": count}
        if extended:
            metadata["extended_properties"] = True
        for key, name in (("charge", "charge"), ("multiplicity", "spin_multiplicity")):
            if key in atoms.info:
                value = atoms.info[key]
                if (
                    isinstance(value, (bool, np.bool_))
                    or not isinstance(value, (int, float, np.integer, np.floating))
                    or not float(value).is_integer()
                    or (key == "multiplicity" and value < 1)
                ):
                    raise ValueError(f"invalid_declared_{key}")
                metadata[name] = {"value": int(value), "presence": "declared"}
        if "atom_id" in atoms.arrays:
            ids = _plain(atoms.arrays["atom_id"])
            if any(type(i) not in (int, str) for i in ids) or len(set(ids)) != len(ids):
                raise ValueError("invalid_or_duplicate_atom_id")
            metadata["atom_properties"] = [{"atom_id": i} for i in ids]
        if bound := bound_sd_record(atoms):
            for key in ("charge", "spin_multiplicity"):
                if key in metadata and metadata[key]["value"] != bound[1][key]["value"]:
                    raise ValueError("bound_sd_record_state_changed")
            metadata.update(bound[1])
            metadata["sd_source"] = atoms.info.get("cc_sd_source")
            metadata["sd_frame"] = int(atoms.info["cc_sd_frame"])
        return atoms, metadata
    except (IndexError, KeyError, TypeError, RuntimeError, StopIteration, OSError) as exc:
        raise ValueError("xyz_structure_parse_failed") from exc


def molecular_adsorbate(
    content: bytes, fmt: str, frame: int | None
) -> tuple[list[tuple[str, list[float]]], dict[str, Any]]:
    """Read one finite molecule, preserving the source rows used by placement."""
    from ase.data import chemical_symbols

    if fmt in {"sdf", "mol"}:
        atoms, info = sd_atoms(content, frame)
    elif fmt in {"xyz", "extxyz"}:
        atoms, info = read_xyz_record(content, frame)
        if atoms.pbc.any():
            raise ValueError("periodic_adsorbate_requires_explicit_finite_molecule")
        if atoms.constraints:
            raise ValueError("constrained adsorbate requires explicit constraint mapping")
        if fmt == "xyz" and (atoms.cell.any() or info.get("extended_properties")):
            fmt = "extxyz"
    else:
        raise ValueError("unsupported_molecular_adsorbate_format")
    if info.get("component_count", 1) != 1:
        raise ValueError("select_one_adsorbate_component_before_placement")
    if info.get("coordinate_dimension", 3) != 3:
        raise ValueError("three_dimensional_adsorbate_required")
    if info.get("unrepresented_hydrogen_count", 0):
        raise ValueError("adsorbate_requires_explicit_hydrogen_coordinates")
    if (atoms.numbers <= 0).any():
        raise ValueError("adsorbate_requires_real_elements")
    info.update(input_format=fmt, source_sha256="sha256:" + sha256(content).hexdigest())
    symbols = [chemical_symbols[z] for z in atoms.numbers]
    return list(zip(symbols, atoms.positions.tolist(), strict=True)), info


def read_xyz_structure(engine: str, path: str, content: bytes) -> dict[str, Any]:
    atoms, frames, plain = _read(content)
    blockers = []
    try:
        if bound_sd_record(atoms):
            blockers.append("bound_sd_record_requires_graph_aware_export")
    except ValueError as exc:
        raise ScientificEditError("invalid_bound_sd_record") from exc
    if frames != 1:
        blockers.append("multiple_structure_frames_require_explicit_frame_selection")
    labelled = bool(getattr(atoms.calc, "results", {})) or any(
        key.casefold() in XYZ_RESULT_KEYS for key in (*atoms.info, *atoms.arrays)
    )
    if labelled:
        blockers.append("labelled_structure_geometry_requires_explicit_label_removal")
    constraints = constraints_from_ase(atoms, source_site_ids(content, len(atoms)))
    fixed = bool(
        atoms.constraints
        or (not plain and atoms.info)
        or set(atoms.arrays) - {"numbers", "positions"}
    )
    return structure_dto(
        engine=engine,
        path=path,
        content=content,
        format="xyz" if plain else "extxyz",
        symbols=atoms.get_chemical_symbols(),
        positions=atoms.positions.tolist(),
        cell=atoms.cell.array.tolist(),
        pbc=atoms.pbc.tolist(),
        blockers=blockers,
        constraints=constraints,
        capabilities=structure_capabilities(
            {
                "coordinates": True,
                "cell": "plain_xyz_cannot_represent_periodic_cell" if plain else True,
                "elements": "site_properties_require_explicit_mapping" if fixed else True,
                "atom_count": "site_properties_require_explicit_mapping" if fixed else True,
                "constraints": "plain_xyz_cannot_represent_constraints" if plain else True,
            },
            blockers=blockers,
            precision={"coordinates": 1e-8, "cell": 1e-8},
            requires_regeneration={
                key: ["input_bundle_check"]
                for key in ("coordinates", "cell", "elements", "atom_count", "constraints")
            },
            save_formats=("xyz", "extxyz", "vasp", "cif"),
            conversion_blockers=[
                item
                for item in blockers
                if item != "labelled_structure_geometry_requires_explicit_label_removal"
            ],
        ),
        metadata={
            "adapter_version": "ase-xyz-workbench-v1",
            "frames": frames,
            "info": _plain(atoms.info),
            "site_properties": _plain(
                {
                    key: value
                    for key, value in atoms.arrays.items()
                    if key not in {"numbers", "positions"} and key.casefold() not in XYZ_RESULT_KEYS
                }
            ),
            "constraints": _plain([constraint.todict() for constraint in atoms.constraints]),
            "has_calculation_labels": labelled,
        },
    )


def write_xyz_structure(
    engine: str, path: str, content: bytes, geometry: Mapping[str, Any]
) -> bytes:
    import numpy as np
    from ase import Atoms
    from ase.io import write

    proposed = checked_geometry(geometry)
    original = read_xyz_structure(engine, path, content)
    if "constraints" not in proposed:
        retained = set(proposed["site_ids"])
        proposed["constraints"] = [
            item for item in original["constraints"] if item["site_id"] in retained
        ]
    if same_geometry(original, proposed):
        return content
    if original["blockers"]:
        raise ScientificEditError("xyz_geometry_edit_blocked", blockers=original["blockers"])
    atoms, _, plain = _read(content)
    fixed = bool(
        original["metadata"]["site_properties"] or atoms.constraints or (not plain and atoms.info)
    )
    if fixed:
        require_fixed_sites(original, proposed)
        edited = atoms.copy()
        edited.set_cell(proposed["cell"], scale_atoms=False)
        edited.set_pbc(proposed["pbc"])
        edited.set_positions(proposed["positions"], apply_constraint=False)
    else:
        allowed = set(original["site_ids"])
        if any(
            identifier not in allowed and not identifier.startswith("new:")
            for identifier in proposed["site_ids"]
        ):
            raise ScientificEditError("xyz_site_id_not_bound_to_source")
        try:
            edited = Atoms(
                proposed["symbols"],
                positions=proposed["positions"],
                cell=proposed["cell"],
                pbc=proposed["pbc"],
            )
        except (ValueError, KeyError) as exc:
            raise ScientificEditError("xyz_elements_invalid") from exc
        edited.info = atoms.info.copy()
    if plain and (proposed["pbc"] != [False, False, False] or np.any(proposed["cell"])):
        raise ScientificEditError("plain_xyz_cannot_represent_periodic_cell")
    if plain and proposed["constraints"]:
        raise ScientificEditError("plain_xyz_cannot_represent_constraints")
    proposed["constraints"], losses = target_constraints(proposed, "extxyz")
    if losses:
        raise ScientificEditError("extxyz_partial_constraints_require_cartesian_components")
    apply_geometry_constraints(edited, proposed["constraints"], proposed["site_ids"])
    buffer = io.StringIO()
    try:
        write(buffer, edited, format="xyz" if plain else "extxyz")
        output = buffer.getvalue()
        if plain:
            lines = output.splitlines(keepends=True)
            lines[1] = content.decode("utf-8").splitlines(keepends=True)[1]
            output = "".join(lines)
        encoded = output.encode("utf-8")
        reread = read_xyz_structure(engine, path, encoded)
    except (TypeError, ValueError, KeyError, RuntimeError) as exc:
        raise ScientificEditError("xyz_metadata_cannot_be_written_losslessly") from exc
    ids = dict(zip(reread["site_ids"], proposed["site_ids"], strict=True))
    mapped = {
        **reread,
        "constraints": [
            {**item, "site_id": ids[item["site_id"]]} for item in reread["constraints"]
        ],
    }
    if not same_geometry(mapped, proposed, atol=1e-8):
        raise ScientificEditError("xyz_geometry_round_trip_mismatch")
    for field in ("info", "site_properties"):
        if original["metadata"][field] != reread["metadata"][field]:
            raise ScientificEditError("xyz_metadata_round_trip_mismatch")
    return encoded


def _read(content: bytes) -> tuple[Any, int, bool]:
    import numpy as np
    from ase import Atoms
    from ase.io import read

    try:
        block, _, count = _xyz_block(content, 0)
        text = block.decode("utf-8")
        _check_xyz_columns(text.splitlines())
        frames = cast(list[Atoms], read(io.StringIO(text), index=":", format="extxyz"))
        if (
            not frames
            or not len(frames[0])
            or not np.isfinite(frames[0].positions).all()
            or not np.isfinite(frames[0].cell.array).all()
        ):
            raise ValueError("empty or non-finite structure")
        first_lines = text.splitlines()
        plain = not any(
            key in first_lines[1] for key in ("Properties=", "Lattice=", "pbc=")
        ) and all(len(line.split()) == 4 for line in first_lines[2 : 2 + len(frames[0])])
    except (
        ValueError,
        IndexError,
        TypeError,
        KeyError,
        UnicodeDecodeError,
        RuntimeError,
        OSError,
    ) as exc:
        raise ScientificEditError("xyz_structure_parse_failed") from exc
    return frames[0], count, plain


def _plain(value: Any) -> Any:
    return json.loads(
        json.dumps(
            value,
            default=lambda item: item.tolist() if hasattr(item, "tolist") else item.item(),
            allow_nan=False,
        )
    )
