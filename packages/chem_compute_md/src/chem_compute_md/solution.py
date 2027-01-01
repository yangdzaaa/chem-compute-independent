"""Dry packing plan and explicit local topology cross-check."""

import math
import re
from typing import Any, BinaryIO

_MOLECULES_PER_NM3_PER_MOLAR = 0.602214076


def _salt_components(spec, box):
    """Round formula units once, then expand the declared stoichiometry."""
    additions = {}
    charges = {}
    report = {}
    for salt in spec.get("salts", []):
        name = salt["name"]
        target = salt["target_mol_L"]
        ions = salt["ions"]
        lo, hi = salt.get("z_nm", [0, box[2]])
        if (
            not isinstance(name, str)
            or not name
            or name in report
            or not math.isfinite(target)
            or target <= 0
            or not 0 <= lo < hi <= box[2]
            or not isinstance(ions, list)
            or len(ions) < 2
        ):
            raise ValueError(
                "salt requires a unique name, positive target, region and explicit ions"
            )
        volume = box[0] * box[1] * (hi - lo)
        factor = volume * _MOLECULES_PER_NM3_PER_MOLAR
        number = math.floor(target * factor + 0.5)
        if number < 1:
            raise ValueError(f"{name} rounds to zero formula units")
        net_charge = 0.0
        counts = {}
        for ion in ions:
            species, charge, coefficient = ion["name"], ion["charge_e"], ion["coefficient"]
            if (
                species in counts
                or type(coefficient) is not int
                or coefficient < 1
                or not math.isfinite(charge)
                or charge == 0
            ):
                raise ValueError(f"{name} has invalid stoichiometry")
            counts[species] = number * coefficient
            net_charge += coefficient * charge
            if charges.setdefault(species, charge) != charge:
                raise ValueError(f"{species} has conflicting salt charges")
            regions = additions.setdefault(species, {})
            regions[lo, hi] = regions.get((lo, hi), 0) + counts[species]
        if abs(net_charge) > 1e-6:
            raise ValueError(f"{name} formula is not charge neutral")
        report[name] = {
            "formula_units": number,
            "region_nm3": volume,
            "target_mol_L": target,
            "actual_mol_L": number / factor,
            "ion_counts": counts,
        }
    salt_components = [
        {"name": name, "charge_e": charges[name], "salt_regions": regions}
        for name, regions in additions.items()
    ]
    return [*spec.get("components", []), *salt_components], report


def packing(spec, coordinate):
    box = spec["box_nm"]
    tol = spec["tolerance_angstrom"]
    seed = spec["seed"]
    if (
        len(box) != 3
        or not math.isfinite(tol)
        or tol <= 0
        or any(not math.isfinite(d) or d * 10 <= tol for d in box)
    ):
        raise ValueError("invalid box or contact tolerance")
    if (
        type(seed) is not int
        or seed <= 0
        or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\.gro", coordinate)
    ):
        raise ValueError("require positive seed, components and GRO basename")
    components, salts = _salt_components(spec, box)
    if not components:
        raise ValueError("provide packing components or salts")
    local = {}
    lines = [f"tolerance {tol:g}", f"seed {seed}", "filetype pdb", "output packed.pdb"]
    # Fixed PDBs retain their original labels. If the next template also
    # starts at chain A, residue 1, PDB readers can merge the two molecules
    # and drop duplicate atom names. TER preserves multi-residue templates.
    delimit = len(components) > 1 and any(row.get("fixed") for row in components)
    if delimit:
        lines.append("add_amber_ter")
    names = set()
    molecules = ["[ molecules ]"]
    charge = 0
    molarity = {}
    counts = {}
    deviations = {}
    strength = 0.0
    component_charges = {}
    packing_regions = {}
    for row in components:
        name, count, q = row["name"], row.get("count"), row["charge_e"]
        fixed = row.get("fixed", False)
        if type(fixed) is not bool or (fixed and (count != 1 or "z_nm" in row)):
            raise ValueError(f"{name}: fixed component requires count=1 and absolute PDB positions")
        lo, hi = row.get("z_nm", [0, box[2]])
        region = box[0] * box[1] * (hi - lo)
        salt_regions = row.get("salt_regions")
        if salt_regions is not None:
            count = sum(salt_regions.values())
            # A shared ion can be packed in several regions. Normalize its combined
            # concentration by the volume of their union.
            upper = 0.0
            span = 0.0
            for a, b in sorted(salt_regions):
                span += max(0.0, b - max(a, upper))
                upper = max(upper, b)
            region = box[0] * box[1] * span
        elif not 0 <= lo < hi <= box[2] or (hi - lo) * 10 <= tol:
            raise ValueError(f"{name}: invalid or too narrow z_nm slab")
        if "target_mol_L" in row:
            target = row["target_mol_L"]
            if count is not None or not math.isfinite(target) or target <= 0:
                raise ValueError("specify count or positive target_mol_L")
            count = math.floor(target * region * _MOLECULES_PER_NM3_PER_MOLAR + 0.5)
            if not count:
                raise ValueError(f"{name} rounds to zero molecules; enlarge box")
        if (
            name in names
            or not re.fullmatch("[A-Za-z0-9_+-]+", name)
            or name.lower() == "packed"
            or type(count) is not int
            or count <= 0
            or not math.isfinite(q)
        ):
            raise ValueError("invalid component name, count or charge")
        names.add(name)
        component_charges[name] = q
        packing_regions[name] = []
        for (a, b), amount in (salt_regions or {(lo, hi): count}).items():
            if (b - a) * 10 <= tol:
                raise ValueError(f"{name}: invalid or too narrow z_nm slab")
            bounds = " ".join(
                f"{v:g}"
                for v in (
                    tol / 2,
                    tol / 2,
                    a * 10 + tol / 2,
                    box[0] * 10 - tol / 2,
                    box[1] * 10 - tol / 2,
                    b * 10 - tol / 2,
                )
            )
            lines.extend(
                [
                    f"structure {name}.pdb",
                    f"  number {amount}",
                    "  fixed 0 0 0 0 0 0" if fixed else f"  inside box {bounds}",
                    "end structure",
                ]
            )
            if not fixed:
                packing_regions[name].append(dict(z_nm=[a, b], count=amount))
        molecules.append(f"{name} {count}")
        charge += q * count
        molarity[name] = count / math.prod(box) / _MOLECULES_PER_NM3_PER_MOLAR
        counts[name] = count
        if not fixed:
            local[name] = count / region / _MOLECULES_PER_NM3_PER_MOLAR
            strength += 0.5 * molarity[name] * q * q
        if "target_mol_L" in row:
            deviations[name] = local[name] - row["target_mol_L"]
    if abs(charge) > 1e-6:
        raise ValueError(f"non-neutral mixture: {charge:g} e")
    # editconf -box otherwise translates the geometric center to box/2.
    # Preserve the original origin for fixed templates and absolute slabs.
    preserve_origin = any(row.get("fixed") for row in components) or any(
        region["z_nm"] != [0, box[2]]
        for regions in packing_regions.values()
        for region in regions
    )
    return dict(
        input="\n".join(lines) + "\n",
        command="packmol < packmol.inp",
        **(
            dict(
                pdb_boundaries="Requires Packmol add_amber_ter. Preserve TER between molecules; verify atom counts after conversion."
            )
            if delimit
            else {}
        ),
        molecules="\n".join(molecules) + "\n",
        nominal_mol_L=molarity,
        region_mol_L=local,
        normalization="Nominal and mobile ionic strength use total box volume. Salt targets use the declared slab. Shared-ion regional concentrations use the union of geometric slabs before contact margins.",
        counts=counts,
        component_charge_e=component_charges,
        salts=salts,
        packing_regions=packing_regions,
        rounding_error_mol_L=deviations,
        ionic_strength_mol_L=strength,
        net_charge_e=charge,
        conversion_argv=[
            "gmx",
            "editconf",
            "-f",
            "packed.pdb",
            "-o",
            coordinate,
            *(["-noc"] if preserve_origin else []),
            "-box",
            *map(str, box),
        ],
        execution_performed=False,
    )


def check_gro_numbers(source: BinaryIO) -> None:
    """Catch nonfinite literals that editconf and grompp can pass through into a TPR.

    Only inspect numeric columns of the initial GRO frame. Leave other format
    checks to the readers. In particular a title, residue or atom can contain NAN.
    """
    source.readline()
    try:
        count = int(source.readline())
    except ValueError:
        return
    for index, line in enumerate(source):
        values = line[20:] if index < count else line
        lower = values.lower()
        if b"nan" in lower or b"inf" in lower:
            where = f"atom {index + 1} position or velocity" if index < count else "box"
            raise ValueError(f"nonfinite GRO {where}; check the packing output before grompp")
        if index >= count:
            break


def topology_check(
    coordinate, topology, recipe=None, cutoff_nm=None, *, verify_packmol_positions=False
):
    observed, _ = _inspect_topology(
        coordinate,
        topology,
        recipe,
        cutoff_nm,
        prepare_run=cutoff_nm is not None,
        verify_packmol_positions=verify_packmol_positions,
    )
    return observed


def _packing_coordinates(plan, blocks, position_nm, box):
    """Verify post-Packmol molecule blocks against their original geometric regions."""
    import numpy as np

    placements = []
    for block in blocks:
        name = block["name"]
        offset = block["start_index"]
        atoms = block["atoms_per_molecule"]
        for region in plan["packing_regions"][name]:
            lo, hi = region["z_nm"]
            stop = offset + region["count"] * atoms
            xyz = position_nm[offset:stop]
            lower = xyz.min(axis=0)
            upper = xyz.max(axis=0)
            if np.any(lower < np.array([0, 0, lo]) - 0.001) or np.any(
                upper > np.array([*box[:2], hi]) + 0.001
            ):
                raise ValueError(
                    f"Packmol component {name} has atoms outside assigned slab [{lo}, {hi}] nm in block {offset}:{stop}"
                )
            placements.append(
                dict(
                    name=name,
                    z_nm=region["z_nm"],
                    molecules=region["count"],
                    start_index=offset,
                    stop_exclusive=stop,
                    observed_z_nm=[float(lower[2]), float(upper[2])],
                )
            )
            offset = stop
    return placements


def _packing_contacts(
    plan: dict[str, Any],
    blocks: list[dict[str, Any]],
    positions: Any,
    cell: Any,
    tolerance_angstrom: float,
) -> dict[str, Any]:
    """Screen the initial periodic GRO, not isolated templates or an equilibrated liquid."""
    import numpy as np
    from scipy.spatial import cKDTree

    box = np.diag(cell)
    if np.any(cell != np.diag(box)):
        raise ValueError("Packmol contact verification requires an orthorhombic GRO box")
    target = tolerance_angstrom / 10
    # Explicit screening allowances, not a fitted packing precision. The
    # default-radius convention is documented under tolerance_precision at
    # https://m3g.github.io/Packmol.jl/stable/input_files/global_keywords/
    # Each coordinate can round by half a PDB (0.001 Å) and GRO (0.001 nm)
    # increment. Opposite rounding on two atoms adds one full increment.
    rounding = math.sqrt(3) * 0.0011
    clearance = max(0.0, target * 0.95 - rounding)
    xyz = positions % box
    xyz[xyz == box] = 0.0  # Negative sub-ulp coordinates can round up on wrapping.
    tree = cKDTree(xyz, boxsize=box)
    owner = np.empty(len(xyz), dtype=np.int64)
    mobile = 0
    for block in blocks:
        first = block["start_index"]
        count = block["count"]
        size = block["atoms_per_molecule"]
        owner[first : block["stop_exclusive"]] = np.repeat(first + np.arange(count) * size, size)
    for block in blocks:
        if not plan["packing_regions"][block["name"]]:
            continue
        mobile += block["count"]
        for i in range(block["start_index"], block["stop_exclusive"]):
            # One neighbor list at a time, including fixed-mobile contacts.
            for j in tree.query_ball_point(xyz[i], clearance):
                if owner[i] == owner[j]:
                    continue
                delta = xyz[i] - xyz[j]
                d = float(np.linalg.norm(delta - box * np.rint(delta / box)))
                if d == 0 or d < clearance:
                    raise ValueError(
                        f"Packmol periodic intermolecular contact between atoms {i} and {j} "
                        f"(zero-based): {d:g} nm; target {target:g} nm, "
                        f"minimum after allowances {clearance:g} nm; overlaps forbidden"
                    )
    return dict(
        mobile_molecules=mobile,
        target_nm=target,
        packing_allowance_nm=0.05 * target,
        rounding_allowance_nm=rounding,
        minimum_allowed_nm=clearance,
        allowance_basis="Screen assumes 5% of target (Packmol default-radius tolerance_precision convention) "
        "plus worst-case pair rounding for 0.001 angstrom PDB and 0.001 nm GRO.",
        scope="Independent orthorhombic periodic GRO check. Only intermolecular pairs involving mobile molecules. "
        "Exact coincidences rejected. Not evidence of solver precision, periodic packing or equilibration.",
    )


_SYSTEM_SCOPE = (
    "Resolved OpenMM base System XML; excludes added umbrella, barostat, "
    "integrator and dynamic state (positions, velocities, time)."
)


def _inspect_topology(
    coordinate,
    topology,
    recipe=None,
    cutoff_nm=None,
    *,
    prepare_run=False,
    legacy_gro_verification=False,
    processed_only=False,
    verify_packmol_positions=False,
    charge_audit=None,
):
    import hashlib
    from pathlib import Path

    import numpy as np
    from openmm import NonbondedForce, XmlSerializer, unit
    from openmm.app import CutoffPeriodic, GromacsGroFile, GromacsTopFile

    sources = {}

    class TrackedTopology(GromacsTopFile):
        def _processFile(self, file):
            path = Path(file).absolute()
            if processed_only and (sources or path != top_path):
                raise ValueError("processed TOP must be self-contained")
            before = _file_stamp(path)
            if sources.setdefault(path, before) != before:
                raise ValueError(f"OpenMM input changed during preparation: {path.name}")
            super()._processFile(file)
            # Check before OpenMM expands any untrusted archive repetition counts.
            if processed_only and (
                any(n <= 0 or not self._moleculeTypes[name].atoms for name, n in self._molecules)
                or sum(n * len(self._moleculeTypes[name].atoms) for name, n in self._molecules)
                != len(gro.atomNames)
            ):
                raise ValueError("processed TOP counts differ from GRO")

    coordinate_path, top_path = Path(coordinate).absolute(), Path(topology).absolute()
    coordinate_stamp = _file_stamp(coordinate_path)
    if top_path.suffix.lower() in {".prmtop", ".parm7"}:
        if recipe or verify_packmol_positions:
            raise ValueError("Packmol molecule and coordinate checks require GRO/TOP")
        return _inspect_amber(coordinate_path, top_path, cutoff_nm, prepare_run, charge_audit)
    with coordinate_path.open("rb") as source:
        check_gro_numbers(source)
    gro = GromacsGroFile(coordinate)
    frames = gro.getNumFrames()
    if frames != 1 and not (frames > 1 and legacy_gro_verification):
        raise ValueError(
            f"expected a single-frame GRO, found {frames} frames. Extract one chosen frame "
            "and its cell to a new file (e.g. mdtraj.load(path)[index].save_gro(new_path), "
            "zero-based; loads all frames). Recheck atom order and names against TOP. "
            "For existing checkpoints use max_segments=0 with the original inputs to verify only."
        )
    positions = gro.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    if not np.isfinite(positions).all():
        raise ValueError("nonfinite position in GRO coordinates")
    vectors = gro.getPeriodicBoxVectors()
    if vectors is None or any(
        v[i].value_in_unit(unit.nanometer) <= 0 for i, v in enumerate(vectors)
    ):
        raise ValueError("missing positive periodic cell")
    top = TrackedTopology(topology, periodicBoxVectors=vectors)
    cell = np.array([v.value_in_unit(unit.nanometer) for v in vectors])
    if not np.isfinite(cell).all() or np.linalg.det(cell) <= 0:
        raise ValueError("nonfinite or singular GRO cell")
    limit = 0.5 / np.linalg.norm(np.linalg.inv(cell), axis=0).max()
    if cutoff_nm is not None and not 0 < cutoff_nm <= limit:
        raise ValueError(
            f"cutoff_nm exceeds half minimum cell height {limit:g} nm or is nonpositive"
        )
    if top.topology.getNumAtoms() != len(gro.atomNames):
        if recipe and len(gro.atomNames) < top.topology.getNumAtoms():
            raise ValueError(
                "coordinate and topology atom count or names differ: GRO has "
                f"{len(gro.atomNames)} atoms, expected {top.topology.getNumAtoms()}. "
                "Check packed.pdb and TOP molecule counts. If residue labels repeat at "
                "template boundaries, regenerate with add_amber_ter and preserve TER during conversion."
            )
        raise ValueError("coordinate and topology atom count or names differ")
    # GromacsTopFile normalizes e.g. SOL/OW/HW1/HW2 to HOH/O/H1/H2,
    # while GromacsGroFile preserves the source names. Match a complete
    # ordered column, not an arbitrary mixture of per-atom aliases.
    source_names = normalized_names = True
    atoms = iter(top.topology.atoms())
    for name, count in top._molecules:
        for _ in range(count):
            for fields in top._moleculeTypes[name].atoms:
                atom = next(atoms)
                label = gro.atomNames[atom.index]
                source_names = source_names and label == fields[4]
                normalized_names = normalized_names and label == atom.name
                if not (source_names or normalized_names):
                    raise ValueError(
                        f"coordinate and topology atom count or names differ at atom index "
                        f"{atom.index}; use TOP labels or OpenMM labels in the same order"
                    )
                residue = gro.residueNames[atom.index]
                if residue not in (fields[3], atom.residue.name):
                    raise ValueError(
                        f"coordinate and topology residue identity at atom index {atom.index} "
                        f"differs: coordinate {residue}, topology {fields[3]} ({name})"
                    )
    setup = dict(nonbondedMethod=CutoffPeriodic, nonbondedCutoff=cutoff_nm) if prepare_run else {}
    system = top.createSystem(rigidWater=False, **setup)
    for i in range(system.getNumParticles()):
        mass = system.getParticleMass(i).value_in_unit(unit.dalton)
        if not math.isfinite(mass) or mass < 0 or (mass == 0 and not system.isVirtualSite(i)):
            raise ValueError(f"invalid particle mass at index {i}")
    forces = [f for f in system.getForces() if isinstance(f, NonbondedForce)]
    if len(forces) != 1 or system.getNumParticles() != len(gro.positions):
        raise ValueError("unsupported nonbonded model or particle count mismatch")
    # Use OpenMM's resolved molecule list so included topologies and defines
    # follow the same preprocessor as the force-field parameters.
    counts = {}
    charges = {}
    offset = 0
    blocks = []
    for name, count in top._molecules:
        size = len(top._moleculeTypes[name].atoms)
        if count <= 0 or not size:
            raise ValueError("invalid molecule count or size")
        counts[name] = counts.get(name, 0) + count
        blocks.append(
            dict(
                name=name,
                count=count,
                start_index=offset,
                stop_exclusive=offset + size * count,
                atoms_per_molecule=size,
                force_field_types=[a[1] for a in top._moleculeTypes[name].atoms],
            )
        )
        charges[name] = sum(
            forces[0].getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
            for i in range(offset, offset + size)
        )
        offset += size * count
    if offset != system.getNumParticles():
        raise ValueError("molecule sizes do not cover system particles")
    placements = None
    if verify_packmol_positions and not recipe:
        raise ValueError("verify_packmol_positions needs the original packmol recipe")
    if recipe:
        plan = packing(recipe, coordinate_path.name)
        if list(plan["counts"].items()) != list(top._molecules):
            raise ValueError("Packmol and topology molecule order or counts differ")
        for name, charge in plan["component_charge_e"].items():
            if not math.isclose(charges[name], charge, abs_tol=1e-4):
                raise ValueError(f"charge mismatch for {name}")
        for axis, vec in enumerate(vectors):
            if any(
                not math.isclose(v, recipe["box_nm"][axis] if axis == j else 0.0, abs_tol=1e-5)
                for j, v in enumerate(vec.value_in_unit(unit.nanometer))
            ):
                raise ValueError("Packmol and GRO cells differ")
        if verify_packmol_positions:
            placements = _packing_coordinates(plan, blocks, positions, recipe["box_nm"])
    for i in range(system.getNumParticles()):
        _, sigma, epsilon = forces[0].getParticleParameters(i)
        if any(
            not math.isfinite(v) or v < 0
            for v in (
                sigma.value_in_unit(unit.nanometer),
                epsilon.value_in_unit(unit.kilojoule_per_mole),
            )
        ):
            raise ValueError(f"invalid nonbonded parameter at index {i}")
    for i in range(forces[0].getNumExceptions()):
        _, _, charge_product, sigma, epsilon = forces[0].getExceptionParameters(i)
        values = (
            charge_product.value_in_unit(unit.elementary_charge**2),
            sigma.value_in_unit(unit.nanometer),
            epsilon.value_in_unit(unit.kilojoule_per_mole),
        )
        if not all(math.isfinite(value) for value in values) or min(values[1:]) < 0:
            raise ValueError(f"invalid nonbonded pair override at index {i}")
    charge = sum(
        forces[0].getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
        for i in range(system.getNumParticles())
    )
    if not math.isfinite(charge) or abs(charge) > 1e-4:
        raise ValueError(f"check net charge {charge} e")
    for i in range(system.getNumConstraints()):
        a, b, d = system.getConstraintParameters(i)
        length = d.value_in_unit(unit.nanometer)
        if a == b or not math.isfinite(length) or length <= 0:
            raise ValueError(f"invalid constraint {i} between {a} and {b}")
    terms = {}
    for force in system.getForces():
        force_type = type(force).__name__
        for kind, attribute in (
            ("bond", "getNumBonds"),
            ("angle", "getNumAngles"),
            ("torsion", "getNumTorsions"),
            ("pair_override", "getNumExceptions"),
        ):
            counter = getattr(force, attribute, None)
            if counter is not None:
                terms[f"{force_type}.{kind}"] = counter()
    defaults = top._defaults
    mixing = {
        "1": "geometric_C6_C12",
        "2": "arithmetic_sigma_geometric_epsilon",
        "3": "geometric_sigma_epsilon",
    }
    coordinate_hash = _verified_digest(coordinate_path, coordinate_stamp)
    top_hashes = {path: _verified_digest(path, before) for path, before in sources.items()}
    for path, before in [(coordinate_path, coordinate_stamp), *sources.items()]:
        if _file_stamp(path) != before:
            raise ValueError(f"OpenMM input changed during preparation: {path.name}")
    xml = XmlSerializer.serialize(system)
    observed = dict(
        coordinate_sha256=coordinate_hash,
        topology_sha256=top_hashes[top_path],
        topology_sources=[
            dict(path=str(path.resolve()), sha256=digest) for path, digest in top_hashes.items()
        ],
        force_terms=terms,
        mixing_rule=mixing[defaults[1]],
        scale_14_lj=float(defaults[3]),
        scale_14_coulomb=float(defaults[4]),
        atom_blocks=blocks,
        volume_nm3=float(np.linalg.det(cell)),
        cell_nm=cell.tolist(),
        max_cutoff_nm=float(limit),
        constraints=system.getNumConstraints(),
        cutoff_nm=cutoff_nm,
        nonbonded_method="CutoffPeriodic" if prepare_run else "NoCutoff",
        fingerprint_scope=_SYSTEM_SCOPE,
        particles=system.getNumParticles(),
        system_sha256=hashlib.sha256(xml.encode()).hexdigest(),
        molecule_counts=counts,
        molecule_charges_e=charges,
        net_charge_e=charge,
        forces=[type(f).__name__ for f in system.getForces()],
        energy_evaluated=False,
    )
    if not source_names:
        observed["gro_openmm_aliases"] = True
    if frames > 1:
        observed["legacy_gro_input"] = dict(
            frame_count=frames,
            coordinate_frame_zero_based=0,
            cell_frame_zero_based=0,
            scope="Verification only. Earlier OpenMM preparation used frame 0 and its box. "
            "The simulation state is loaded from the recorded checkpoint, not the last GRO frame.",
        )
    if placements is not None:
        observed["packing_placement"] = dict(
            status="geometric_regions_checked",
            regions=placements,
            periodic_contacts=_packing_contacts(
                plan, blocks, positions, cell, recipe["tolerance_angstrom"]
            ),
            tolerance_nm=0.001,
            definition="Each mobile molecule block is checked against its declared initial region. Fixed template positions require the original PDB.",
        )
    if charge_audit is not None:
        observed["charge_audit"] = _audit_atom_charges(top.topology, forces[0], charge_audit)
    return observed, (gro, top, xml)


def _file_stamp(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_ctime_ns, stat.st_mtime_ns


def _verified_digest(path, before):
    from hashlib import file_digest

    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if _file_stamp(path) != before:
        raise ValueError(f"OpenMM input changed during preparation: {path.name}")
    return digest


def _audit_atom_charges(topology, nonbonded, audit):
    from openmm import unit

    atoms = list(topology.atoms())
    source = audit["source_ref"]
    tolerance = audit.get("tolerance_e", 1e-4)
    rows = audit["atoms"]
    indices = [row["index"] for row in rows]
    if (
        not source.strip()
        or not 0 < tolerance <= 1
        or not 1 <= len(rows) <= 4096
        or len(set(indices)) != len(indices)
        or any(type(i) is not int or not 0 <= i < len(atoms) for i in indices)
    ):
        raise ValueError(
            "charge_audit requires a source, positive tolerance and distinct topology indices"
        )
    deviations = []
    for row in rows:
        index = row["index"]
        atom = atoms[index]
        observed = nonbonded.getParticleParameters(index)[0].value_in_unit(unit.elementary_charge)
        expected = row["charge_e"]
        if atom.name != row["name"] or not math.isfinite(expected) or not math.isfinite(observed):
            raise ValueError(f"charge_audit atom identity or charge is invalid at index {index}")
        difference = abs(observed - expected)
        if difference > tolerance:
            raise ValueError(
                f"charge_audit mismatch at atom {index} ({atom.name}): {observed:g} e vs {expected:g} e"
            )
        deviations.append(difference)
    return dict(
        source_ref=source,
        scope="explicit_atom_subset",
        checked_atoms=len(rows),
        tolerance_e=tolerance,
        max_absolute_difference_e=max(deviations),
    )


def _inspect_amber(coordinate, topology, cutoff_nm, prepare_run, charge_audit):
    from hashlib import sha256

    import numpy as np
    from openmm import NonbondedForce, XmlSerializer, unit
    from openmm.app import AmberInpcrdFile, AmberPrmtopFile, CutoffPeriodic

    if coordinate.suffix.lower() not in {".inpcrd", ".rst7"}:
        raise ValueError("AMBER topology requires an INPCRD or RST7 coordinate file")
    stamps = {path: _file_stamp(path) for path in (coordinate, topology)}
    restart = AmberInpcrdFile(str(coordinate))
    if restart.boxVectors is None:
        raise ValueError("AMBER coordinates require embedded periodic box vectors")
    box = np.array([vector.value_in_unit(unit.nanometer) for vector in restart.boxVectors])
    if not np.isfinite(box).all() or np.linalg.det(box) <= 0:
        raise ValueError("nonfinite or singular AMBER cell")
    cutoff_limit = 0.5 / np.linalg.norm(np.linalg.inv(box), axis=0).max()
    if cutoff_nm is not None and not 0 < cutoff_nm <= cutoff_limit:
        raise ValueError(f"cutoff_nm exceeds half minimum cell height {cutoff_limit:g} nm")
    inpcrd = restart.positions.value_in_unit(unit.nanometer)
    if not np.isfinite(inpcrd).all():
        raise ValueError("nonfinite position in AMBER coordinates")
    parameters = AmberPrmtopFile(str(topology), periodicBoxVectors=restart.boxVectors)
    resolved_topology = parameters.topology
    if len(inpcrd) != resolved_topology.getNumAtoms():
        raise ValueError("AMBER topology and coordinates differ in atom count")
    setup = dict(nonbondedMethod=CutoffPeriodic, nonbondedCutoff=cutoff_nm) if prepare_run else {}
    system = parameters.createSystem(rigidWater=False, **setup)
    nonbonded = [force for force in system.getForces() if isinstance(force, NonbondedForce)]
    if len(nonbonded) != 1 or system.getNumParticles() != len(inpcrd):
        raise ValueError("unsupported AMBER nonbonded model or particle count mismatch")
    charges = []
    for index in range(system.getNumParticles()):
        mass = system.getParticleMass(index).value_in_unit(unit.dalton)
        charge, sigma, epsilon = nonbonded[0].getParticleParameters(index)
        q_e = charge.value_in_unit(unit.elementary_charge)
        magnitudes = [
            mass,
            sigma.value_in_unit(unit.nanometer),
            epsilon.value_in_unit(unit.kilojoule_per_mole),
        ]
        if (
            not math.isfinite(q_e)
            or not np.isfinite(magnitudes).all()
            or min(magnitudes) < 0
            or (mass == 0 and not system.isVirtualSite(index))
        ):
            raise ValueError(f"invalid AMBER particle parameters at index {index}")
        charges.append(q_e)
    net_charge = math.fsum(charges)
    if abs(net_charge) > 1e-4:
        raise ValueError(f"check net charge {net_charge:g} e")
    digests = {path: _verified_digest(path, before) for path, before in stamps.items()}
    if any(_file_stamp(path) != before for path, before in stamps.items()):
        raise ValueError("AMBER inputs changed during preparation")
    xml = XmlSerializer.serialize(system)
    observed = dict(
        format="amber",
        atom_mapping="file_order_and_count_only",
        coordinate_sha256=digests[coordinate],
        topology_sha256=digests[topology],
        topology_sources=[dict(path=str(topology.resolve()), sha256=digests[topology])],
        max_cutoff_nm=float(cutoff_limit),
        cutoff_nm=cutoff_nm,
        nonbonded_method="CutoffPeriodic" if prepare_run else "NoCutoff",
        fingerprint_scope=_SYSTEM_SCOPE,
        volume_nm3=float(np.linalg.det(box)),
        cell_nm=box.tolist(),
        particles=system.getNumParticles(),
        constraints=system.getNumConstraints(),
        system_sha256=sha256(xml.encode()).hexdigest(),
        net_charge_e=net_charge,
        residue_charges_e=[
            dict(
                index=residue.index,
                name=residue.name,
                charge_e=math.fsum(charges[atom.index] for atom in residue.atoms()),
            )
            for residue in resolved_topology.residues()
        ],
        forces=[type(force).__name__ for force in system.getForces()],
        energy_evaluated=False,
    )
    if charge_audit is not None:
        observed["charge_audit"] = _audit_atom_charges(
            resolved_topology, nonbonded[0], charge_audit
        )
    return observed, (restart, parameters, xml)
