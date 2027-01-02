"""Shared ASE-backed XYZ container IO for injected engine adapters."""

from __future__ import annotations

import base64
import io
import json
import re
from collections import deque
from collections.abc import Iterator, Mapping
from hashlib import sha256
from typing import TYPE_CHECKING, Any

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
from chem_compute_core.project_structure_declarations import (
    SD_CHARGE_FIELDS,
    SD_PARENT_FIELDS,
    ase_state_info,
    check_molecular_state,
    check_sd_fields,
    normalize_trajectory_info,
    xyz_boolean,
    xyz_header,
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


def sd_frame_offsets(content: bytes) -> Iterator[tuple[int, int]]:
    """Retain physical record numbers even if an SD entry cannot be parsed."""
    start = 0
    for match in re.finditer(rb"(?m)^\$\$\$\$[ \t]*\r?(?:\n|$)", content):
        yield start, match.end()
        start = match.end()
    if content[start:].strip():
        yield start, len(content)


def read_sd_record(content: bytes, frame: int | None = None) -> tuple[Mol, bytes, int, int]:
    """Select the physical record before parsing so invalid entries cannot shift indices."""
    import numpy as np
    from rdkit import Chem

    offsets = list(sd_frame_offsets(content))
    index = selected_frame(len(offsets), frame, "single_molecule_input_required")
    start, end = offsets[index]
    block = content[start:end]
    supplier = Chem.ForwardSDMolSupplier(io.BytesIO(block), removeHs=False, strictParsing=True)
    mol = next(supplier, None)
    if (
        mol is None
        or not mol.GetNumAtoms()
        or mol.GetNumConformers() != 1
        or not np.isfinite(mol.GetConformer().GetPositions()).all()
    ):
        raise ValueError("invalid_molecular_geometry")
    check_sd_fields(block, mol)
    return mol, block, index, len(offsets)


def _source_record(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("invalid_assembly_parent_mapping")
    return fields


def _assembly_parent(mol: Mol) -> dict[str, Any]:
    """The assembly writer conserves every parent atom, including coproducts."""
    from rdkit import Chem

    error = "invalid_assembly_parent_mapping"
    if not mol.HasProp("output_to_source"):
        raise ValueError(error)
    try:
        records = json.loads(mol.GetProp("source_records"), object_pairs_hook=_source_record)
        rows = json.loads(mol.GetProp("output_to_source"))
    except (ValueError, RecursionError) as exc:
        raise ValueError(error) from exc
    if (
        not isinstance(records, list)
        or not records
        or not isinstance(rows, list)
        or len(rows) != mol.GetNumAtoms()
    ):
        raise ValueError(error)
    sources = []
    for item in records:
        if (
            not isinstance(item, dict)
            or type(item.get("frame")) is not int
            or item["frame"] < 0
            or any(
                not isinstance(item.get(key), str) or not re.fullmatch("[a-f0-9]{64}", item[key])
                for key in ("source_sha256", "record_sha256")
            )
        ):
            raise ValueError(error)
        sources.append({k: item[k] for k in ("frame", "source_sha256", "record_sha256")})
    groups: list[set[int]] = [set() for _ in sources]
    for index, row in enumerate(rows):
        if row is None:
            # Coordination appends exactly one new dative acceptor to a single ligand.
            if (
                len(sources) != 1
                or index != len(rows) - 1
                or not any(
                    b.GetBondType() == Chem.BondType.DATIVE and b.GetEndAtomIdx() == index
                    for b in mol.GetBonds()
                )
            ):
                raise ValueError(error)
            continue
        if (
            not isinstance(row, list)
            or len(row) != 2
            or any(type(v) is not int or v < 0 for v in row)
            or row[0] >= len(groups)
            or row[1] in groups[row[0]]
        ):
            raise ValueError(error)
        groups[row[0]].add(row[1])
    if any(not group or max(group) != len(group) - 1 for group in groups):
        raise ValueError(error)
    return {"declared_parent": {"source_records": sources, "output_to_source": rows}}


def _sd_integer(value: str) -> int:
    # Python's int("0_1") silently selects row 1. SD indices are decimal fields.
    if not re.fullmatch(r"[+-]?[0-9]+", value.strip()):
        raise ValueError("invalid_sd_integer")
    return int(value)


def _conformer_parent(mol: Mol) -> dict[str, Any]:
    """Read the RDKit preparation receipt as a declaration, not proof of the parent."""
    required = ("source_sha256", "source_frame", "output_to_source")
    if mol.HasProp("source_records"):
        if any(mol.HasProp(k) for k in ("source_sha256", "source_frame", "source_component_index")):
            raise ValueError("invalid_conformer_parent_mapping")
        return _assembly_parent(mol)
    if not any(mol.HasProp(k) for k in (*required, "source_component_index")):
        return {}
    if not all(mol.HasProp(k) for k in required):
        raise ValueError("invalid_conformer_parent_mapping")
    digest = mol.GetProp("source_sha256")
    try:
        frame = _sd_integer(mol.GetProp("source_frame"))
        rows = json.loads(mol.GetProp("output_to_source"))
        component = (
            _sd_integer(mol.GetProp("source_component_index"))
            if mol.HasProp("source_component_index")
            else None
        )
    except (ValueError, RecursionError) as exc:
        raise ValueError("invalid_conformer_parent_mapping") from exc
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
    # The conformer writer adds only implicit Hs. Only an explicitly selected
    # component can have gaps in the source row space.
    if not assigned or (component is None and max(assigned) != len(assigned) - 1):
        raise ValueError("invalid_conformer_parent_mapping")
    parent = {"source_sha256": digest, "frame": frame, "output_to_source": rows}
    if component is not None:
        if component < 0:
            raise ValueError("invalid_conformer_parent_mapping")
        parent["component_index"] = component
    return {"declared_parent": parent}


def _check_spin_annotation(spin: int, value: str) -> None:
    """An unqualified spin tag may denote S, 2S or multiplicity. Never infer it."""
    from decimal import Decimal, InvalidOperation

    names = (
        "singlet",
        "doublet",
        "triplet",
        "quartet",
        "quintet",
        "sextet",
        "septet",
        "octet",
        "nonet",
    )
    label = value.strip().casefold()
    if label in names:
        if spin != names.index(label) + 1:
            raise ValueError("conflicting_sd_spin")
        return
    try:
        annotation = Decimal(value)
    except InvalidOperation:
        return  # Opaque third-party annotation.
    if (
        "_" in value
        or not annotation.is_finite()
        or annotation not in (spin, spin - 1, Decimal(spin - 1) / 2)
    ):
        raise ValueError("conflicting_sd_spin")


def sd_identity(mol: Mol) -> dict[str, Any]:
    """Keep CTAB bond direction, explicit atoms and SD declarations distinct."""
    from decimal import Decimal, InvalidOperation

    from rdkit import Chem

    charge = Chem.GetFormalCharge(mol)
    for field in SD_CHARGE_FIELDS:
        if mol.HasProp(field):
            try:
                value = mol.GetProp(field)
                if "_" in value:
                    raise ValueError("invalid_declared_charge")
                declared = Decimal(value)
            except InvalidOperation as exc:
                raise ValueError("invalid_declared_charge") from exc
            if not declared.is_finite() or declared != charge:
                raise ValueError("declared_charge_disagrees_with_graph")
    try:
        spin = _sd_integer(mol.GetProp("multiplicity")) if mol.HasProp("multiplicity") else None
    except ValueError as exc:
        raise ValueError("invalid_multiplicity") from exc
    if spin is not None:
        if spin < 1:
            raise ValueError("invalid_multiplicity")
        if mol.HasProp("spin"):
            _check_spin_annotation(spin, mol.GetProp("spin"))
    unlisted_h = sum(a.GetTotalNumHs() for a in mol.GetAtoms())
    if all(a.GetAtomicNum() for a in mol.GetAtoms()):
        check_molecular_state(
            sum(a.GetAtomicNum() for a in mol.GetAtoms()) + unlisted_h, charge, spin
        )
    donors = None
    if mol.HasProp("donor_idx0"):
        try:
            donors = [_sd_integer(x) for x in mol.GetProp("donor_idx0").split(",")]
        except ValueError as exc:
            raise ValueError("invalid_donor_idx0") from exc
        if len(set(donors)) != len(donors) or any(i < 0 or i >= mol.GetNumAtoms() for i in donors):
            raise ValueError("invalid_donor_idx0")
    return {
        **_conformer_parent(mol),
        **({"sd_spin": mol.GetProp("spin")} if mol.HasProp("spin") else {}),
        "coordinate_dimension": 3 if mol.GetConformer().Is3D() else 2,
        "component_count": len(Chem.GetMolFrags(mol)),
        "unrepresented_hydrogen_count": unlisted_h,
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


def _sd_binding(info: Mapping[str, Any]) -> str:
    # A consistency check for the record's declared location, not authentication.
    parts = [
        info["cc_sd_source"],
        int(info["cc_sd_frame"]),
        int(info["cc_sd_count"]),
        info["cc_sd_digest"],
    ]
    return "sha256:" + sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()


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
    atoms.info["cc_sd_binding"] = _sd_binding(atoms.info)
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
    if "cc_sd_binding" in atoms.info and (
        "cc_sd_digest" not in atoms.info or atoms.info["cc_sd_binding"] != _sd_binding(atoms.info)
    ):
        raise ValueError("bound_sd_record_origin_changed")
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
        or atoms.arrays["cc_source_index"].dtype.kind not in "iu"
        or not np.array_equal(atoms.arrays["cc_source_index"], np.arange(len(atoms)))
        or atoms.numbers.tolist() != [a.GetAtomicNum() for a in mol.GetAtoms()]
        or not np.allclose(atoms.positions, mol.GetConformer().GetPositions(), rtol=0, atol=6e-9)
    ):
        raise ValueError("bound_sd_record_geometry_or_mapping_changed")
    identity = sd_identity(mol)
    _check_carrier_fields(atoms.info, identity)
    return block, identity


def _check_carrier_fields(header: Mapping[str, Any], identity: Mapping[str, Any]) -> None:
    """Never allow a carrier annotation to replace the selected SD record's lineage."""
    import numpy as np

    seen: set[str] = set()
    for name, value in header.items():
        key = name.casefold()
        if key in SD_PARENT_FIELDS or key in {"native_ensemble_sha256", "native_frame_index"}:
            raise ValueError("bound_sd_record_parent_redeclared")
        if key not in (
            *SD_CHARGE_FIELDS,
            "multiplicity",
            "spin_multiplicity",
            "spin",
            "donor_idx0",
        ):
            continue
        if key in seen:
            raise ValueError("duplicate_extxyz_key:" + key)
        seen.add(key)
        if key == "donor_idx0":
            rows = np.atleast_1d(value)
            if rows.dtype.kind not in "iu" or rows.tolist() != identity[key]:
                raise ValueError("bound_sd_record_donors_changed")
        elif key == "spin":
            if identity["spin_multiplicity"]["value"] is not None:
                _check_spin_annotation(identity["spin_multiplicity"]["value"], str(value))
            elif str(value) != identity.get("sd_spin"):
                raise ValueError("bound_sd_record_state_changed")
        else:
            expected = identity["charge" if key in SD_CHARGE_FIELDS else "spin_multiplicity"][
                "value"
            ]
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or value != expected
            ):
                raise ValueError("bound_sd_record_state_changed")


def xyz_frame_offsets(content: bytes) -> Iterator[tuple[int, int]]:
    """Index physical frames without interpreting unselected arrays or losing blank separators."""
    stream = io.BytesIO(content)
    while True:
        start = stream.tell()
        line = stream.readline()
        if not line:
            break
        token = line.strip()
        if not token:
            continue
        if not token.isdigit() and not token.removeprefix(b"+").isdigit():
            raise ValueError("invalid XYZ atom count or truncated frame")
        count = int(token)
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
    # Still scan through EOF to detect truncation and return the physical count.
    # Retain only the requested offset, or a rolling suffix for negative indices.
    target = frame if type(frame) is int else 0
    offsets: deque[tuple[int, int]] = deque(maxlen=min(-target, len(content)) if target < 0 else 1)
    count = 0
    for bounds in xyz_frame_offsets(content):
        if target < 0 or target == count:
            offsets.append(bounds)
        count += 1
    index = selected_frame(count, frame, "select a single XYZ frame with frame")
    start, end = offsets[0]
    return content[start:end], index, count


POTENTIAL_COLUMNS = frozenset({"potcar_label", "potential_label", "potcar", "potential"})


def is_potential_label_column(key: str, values: Any) -> bool:
    # A numeric local potential is not a pseudopotential identifier.
    name = key.casefold()
    return name in POTENTIAL_COLUMNS and (name != "potential" or all(isinstance(v, str) for v in values))


def potential_columns(atoms: Atoms) -> dict[str, list[str]]:
    """Retain per-site labels separately from unique particle IDs (labels may repeat)."""
    columns = {}
    for key, array in atoms.arrays.items():
        if not is_potential_label_column(key, array):
            continue
        values = array.tolist()
        if any(not isinstance(v, str) or not v.strip() for v in values):
            raise ValueError("invalid_site_potential_label")
        if columns and values != next(iter(columns.values())):
            raise ValueError("conflicting_site_potential_label_columns")
        columns[key] = values
    return columns


def _check_xyz_columns(lines: list[str], header: dict[str, Any]) -> None:
    """ASE can supply zero positions or discard trailing fields. Require the actual geometry."""
    properties = header.get("Properties", "species:S:1:pos:R:3")
    columns = str(properties).split(":")
    if len(columns) % 3:
        raise ValueError("invalid_extxyz_properties")
    offsets: dict[str, int] = {}
    integer_ids: list[int] = []
    width = 0
    mask_slice = None
    for i in range(0, len(columns), 3):
        name, kind, size = columns[i : i + 3]
        lower = name.casefold()
        if lower in POTENTIAL_COLUMNS or lower in {
            "id",
            "atom_id",
            "source_index",
            "cc_source_index",
            "move_mask",
            "species",
            "pos",
            "symbols",
            "numbers",
        }:
            name = columns[i] = lower
        # ASE maps the local column "charge" to the calculator array "charges".
        # It shares no state with the scalar frame charge.
        name = {"species": "symbols", "Z": "numbers", "pos": "positions", "charge": "charges"}.get(
            name, name
        )
        n = int(size)
        if (
            not name
            or name in offsets
            or n < 1
            or (name in {"symbols", "numbers"} and n != 1)
            or (name == "positions" and n != 3)
            or (name == "charges" and (n != 1 or kind not in {"R", "I"}))
            or (name in {"source_index", "cc_source_index", "numbers"} and (n != 1 or kind != "I"))
            or (name in {"atom_id", "id"} and (n != 1 or kind not in {"I", "S"}))
            or (name == "move_mask" and (kind != "L" or n not in {1, 3}))
        ):
            raise ValueError("invalid_extxyz_properties")
        if name == "move_mask":
            mask_slice = slice(width, width + n)
        if name in {"id", "atom_id", "source_index", "cc_source_index"} and kind == "I":
            integer_ids.append(width)
        offsets[name] = width
        width += n
    if "positions" not in offsets or not {"numbers", "symbols"}.intersection(offsets):
        raise ValueError("xyz_elements_and_positions_required")
    for row in range(2, 2 + int(lines[0])):
        line = lines[row]
        values = line.split()
        if len(values) != width:
            raise ValueError("xyz_column_count_mismatch")
        for offset in integer_ids:
            # Python int() silently turns string labels such as 0_1 into 1.
            if not re.fullmatch(r"[+-]?[0-9]+", values[offset]):
                raise ValueError("invalid_extxyz_properties")
        if mask_slice:
            values[mask_slice] = [
                "T" if xyz_boolean(v, field="move_mask") else "F" for v in values[mask_slice]
            ]
            lines[row] = " ".join(values)
        if "numbers" in offsets and "symbols" in offsets:
            from ase.data import atomic_numbers

            if atomic_numbers.get(values[offsets["symbols"]].capitalize()) != int(
                values[offsets["numbers"]]
            ):
                raise ValueError("extxyz_species_number_mismatch")
    if "Properties" in header:
        header["Properties"] = ":".join(columns)


def particle_columns(atoms: Atoms) -> dict[str, list[int | str]]:
    """IDs and parent indices stay separate from physical rows and from each other."""
    return particle_properties(atoms.arrays, len(atoms))


def particle_properties(properties: Mapping[str, Any], count: int) -> dict[str, list[int | str]]:
    columns: dict[str, list[int | str]] = {}
    for field in ("id", "atom_id", "source_index"):
        if field not in properties:
            continue
        ids = properties[field]
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        # Multiple descendants of one parent require independent particle IDs.
        parent = field == "source_index"
        unique = not parent or not columns
        if (
            not isinstance(ids, list)
            or len(ids) != count
            or not (
                all(type(i) is int for i in ids)
                or (not parent and all(type(i) is str and i.strip() for i in ids))
            )
            or (parent and any(i < 0 for i in ids))
            or (unique and len(set(ids)) != len(ids))
        ):
            raise ValueError(f"invalid_or_duplicate_{field}")
        columns[field] = ids
    return columns


_SITE_CHARGE_FIELDS = frozenset(
    (*SD_CHARGE_FIELDS, "charges", "partial_charge", "partial_charges", "initial_charges")
)


def is_site_charge_column(name: str) -> bool:
    """A per-site column never acts as a header, even with an identical name."""
    return name.casefold() in _SITE_CHARGE_FIELDS


def _custom_charge_column(name: str) -> bool:
    # ASE only interprets the exact lower-case names. Preserve other spellings
    # verbatim rather than promoting a custom column to a calculator result.
    return name not in {"charge", "charges", "initial_charges"} and is_site_charge_column(name)


def local_charge_columns(atoms: Atoms) -> dict[str, Any]:
    """Keep ASE results, initial guesses and user columns in distinct namespaces."""
    import numpy as np

    columns = {key: values for key, values in atoms.arrays.items() if is_site_charge_column(key)}
    # Never call get_charges() on a live calculator to inspect an input file.
    results = getattr(atoms.calc, "results", {})
    if "charges" in results:
        columns["charges"] = np.asarray(results["charges"])
    for vector in columns.values():
        if (
            vector.shape != (len(atoms),)
            or vector.dtype.kind not in "iuf"
            or not np.isfinite(vector).all()
        ):
            raise ValueError("invalid_local_charge_column")
    return columns


def verify_local_charges(before: Atoms, after: Atoms) -> None:
    import numpy as np

    original, exported = local_charge_columns(before), local_charge_columns(after)
    if original.keys() != exported.keys() or any(
        not np.allclose(values, exported[key], rtol=0, atol=6e-9)
        for key, values in original.items()
    ):
        raise ValueError("local_charge_round_trip_mismatch")


def _trajectory_columns(atoms: Atoms) -> dict[str, object]:
    columns: dict[str, object] = dict(particle_columns(atoms))
    columns.update(potential_columns(atoms))
    for key, values in local_charge_columns(atoms).items():
        if _custom_charge_column(key):
            columns[key] = values.tolist()
    return columns


def _particle_digest(atoms: Atoms, columns: Mapping[str, object]) -> str:
    """Detect stale row labels after an external edit or reordering of a trajectory."""
    source = [atoms.numbers.tolist(), atoms.positions.tolist(), columns]
    return sha256(json.dumps(source, sort_keys=True, allow_nan=False).encode()).hexdigest()


def bind_trajectory_columns(atoms: Atoms) -> None:
    """ASE traj drops custom arrays. Bind a copy to this exact snapshot in its info."""
    if "cc_particle_mapping" in atoms.info:
        raise ValueError("unexpected_trajectory_mapping")
    if columns := _trajectory_columns(atoms):
        atoms.info["cc_particle_mapping"] = {
            "columns": columns,
            "digest": _particle_digest(atoms, columns),
        }


def restore_trajectory_columns(atoms: Atoms) -> None:
    import numpy as np

    normalize_trajectory_info(atoms.info)
    if "cc_particle_mapping" not in atoms.info:
        return
    mapping = atoms.info.pop("cc_particle_mapping")
    columns = mapping.get("columns") if isinstance(mapping, dict) else None
    if (
        not isinstance(columns, dict)
        or not columns
        or any(
            key not in {"id", "atom_id", "source_index"}
            and key.casefold() not in POTENTIAL_COLUMNS and not _custom_charge_column(key)
            for key in columns
        )
        or mapping.get("digest") != _particle_digest(atoms, columns)
    ):
        raise ValueError("trajectory_particle_mapping_changed")
    for key, values in columns.items():
        if key in atoms.arrays or not isinstance(values, list) or len(values) != len(atoms):
            raise ValueError("trajectory_particle_mapping_changed")
        atoms.arrays[key] = np.asarray(values)
    if _trajectory_columns(atoms) != columns:
        raise ValueError("trajectory_particle_mapping_changed")


def declared_state(atoms: Atoms) -> dict[str, int]:
    state = ase_state_info(atoms.info)
    if (
        "cc_sd_record" not in atoms.info
        and not atoms.pbc.any()
        and "charge" in state
        and (atoms.numbers > 0).all()
    ):
        check_molecular_state(int(atoms.numbers.sum()), state["charge"], state.get("multiplicity"))
    return state


def read_xyz_record(content: bytes, frame: int | None) -> tuple[Atoms, dict[str, Any]]:
    import numpy as np
    from ase.io import read

    try:
        block, index, count = _xyz_block(content, frame)
        text = block.decode()
        lines = text.splitlines()
        header = xyz_header(lines[1])
        _check_xyz_columns(lines, header)
        # With VEC rows ASE unconditionally drops the header, including IDs and masks.
        # Lift the cell into the same representation used by the ExtXYZ reader.
        end = 2 + int(lines[0])
        vectors = lines[end:]
        if vectors:
            if len(vectors) > 3 or "Lattice" in header:
                raise ValueError("invalid_xyz_vectors")
            cell = np.zeros((3, 3))
            for axis, vector in enumerate(vectors):
                parts = vector.split()
                if len(parts) != 4 or parts[0] != f"VEC{axis + 1}":
                    raise ValueError("invalid_xyz_vectors")
                cell[axis] = parts[1:]
            pbc = np.arange(3) < len(vectors)
            if "pbc" in header and not np.all(pbc == header["pbc"]):
                raise ValueError("invalid_xyz_vectors")
            header.update(Lattice=cell.T, pbc=pbc.tolist())
            lines[1] = lines[1].strip() or "VEC"
        if vectors or "move_mask" in str(header.get("Properties", "")):
            text = "\n".join(lines[:end]) + "\n"
        atoms = read(io.StringIO(text), format="extxyz", properties_parser=lambda _: header.copy())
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
        if "pbc" in header or "Lattice" in header:
            metadata["declared_boundary"] = True
        if "Properties" in header:
            metadata["extended_properties"] = True
        if "native_ensemble_sha256" in atoms.info:
            metadata["declared_native_frame"] = {
                "ensemble_sha256": atoms.info["native_ensemble_sha256"].removeprefix("sha256:"),
                "frame_index": int(atoms.info["native_frame_index"]),
            }
        for key, value in declared_state(atoms).items():
            name = "spin_multiplicity" if key == "multiplicity" else key
            metadata[name] = {"value": value, "presence": "declared"}
        for field, ids in particle_columns(atoms).items():
            if "atom_properties" not in metadata:
                metadata["atom_properties"] = [{} for _ in ids]
            for prop, v in zip(metadata["atom_properties"], ids, strict=True):
                prop["parent_source_index" if field == "source_index" else field] = v
        if bound := bound_sd_record(atoms):
            props = metadata.get("atom_properties", [])
            metadata.update(bound[1])
            if props:
                for prop, extra in zip(metadata["atom_properties"], props, strict=True):
                    prop.update(extra)
            metadata["sd_source"] = atoms.info.get("cc_sd_source")
            metadata["sd_frame"] = int(atoms.info["cc_sd_frame"])
            metadata["sd_origin_check"] = (
                "consistent" if "cc_sd_binding" in atoms.info else "legacy_unverified"
            )
        return atoms, metadata
    except (
        IndexError,
        KeyError,
        TypeError,
        RuntimeError,
        StopIteration,
        OSError,
        OverflowError,
    ) as exc:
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


def _requires_fixed_xyz_sites(atoms: Atoms, plain: bool) -> bool:
    # A native source can be declared without also declaring a charge or spin.
    return bool(
        atoms.constraints
        or declared_state(atoms)
        or "native_ensemble_sha256" in atoms.info
        or (not plain and atoms.info)
        or set(atoms.arrays) - {"numbers", "positions"}
    )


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
    fixed = _requires_fixed_xyz_sites(atoms, plain)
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
    properties = original["metadata"]["site_properties"]
    if properties:
        # same_geometry ignores IDs. A changed row binding is not a no-op.
        require_fixed_sites(original, proposed)
    if "site_properties" in proposed and proposed["site_properties"] != properties:
        raise ScientificEditError("xyz_site_properties_changed")
    if "constraints" not in proposed:
        retained = set(proposed["site_ids"])
        proposed["constraints"] = [
            item for item in original["constraints"] if item["site_id"] in retained
        ]
    if original["site_ids"] == proposed["site_ids"] and same_geometry(original, proposed):
        return content
    if original["blockers"]:
        raise ScientificEditError("xyz_geometry_edit_blocked", blockers=original["blockers"])
    atoms, _, plain = _read(content)
    if _requires_fixed_xyz_sites(atoms, plain):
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
    try:
        atoms, metadata = read_xyz_record(content, 0)
        count = metadata["frame_count"]
        plain = not (
            metadata.get("extended_properties")
            or metadata.get("declared_boundary")
            or atoms.cell.any()
            or atoms.pbc.any()
        )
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
    return atoms, count, plain


def _plain(value: Any) -> Any:
    return json.loads(
        json.dumps(
            value,
            default=lambda item: item.tolist() if hasattr(item, "tolist") else item.item(),
            allow_nan=False,
        )
    )
