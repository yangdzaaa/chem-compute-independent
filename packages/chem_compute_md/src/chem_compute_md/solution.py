"""Dry packing plan and explicit local topology cross-check."""

import math
import re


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
        or not spec["components"]
        or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\.gro", coordinate)
    ):
        raise ValueError("require positive seed, components and GRO basename")
    bounds = " ".join(f"{v:g}" for v in [tol / 2] * 3 + [10 * d - tol / 2 for d in box])
    lines = [f"tolerance {tol:g}", f"seed {seed}", "filetype pdb", "output packed.pdb"]
    names = set()
    molecules = ["[ molecules ]"]
    charge = 0
    molarity = {}
    counts = {}
    deviations = {}
    strength = 0.0
    for row in spec["components"]:
        name, count, q = row["name"], row.get("count"), row["charge_e"]
        if "target_mol_L" in row:
            target = row["target_mol_L"]
            if count is not None or not math.isfinite(target) or target <= 0:
                raise ValueError("specify count or positive target_mol_L")
            count = math.floor(target * math.prod(box) * 0.602214076 + 0.5)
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
        lines.extend(
            [
                f"structure {name}.pdb",
                f"  number {count}",
                f"  inside box {bounds}",
                "end structure",
            ]
        )
        molecules.append(f"{name} {count}")
        charge += q * count
        molarity[name] = count / math.prod(box) / 0.602214076
        counts[name] = count
        strength += 0.5 * molarity[name] * q * q
        if "target_mol_L" in row:
            deviations[name] = molarity[name] - row["target_mol_L"]
    if abs(charge) > 1e-6:
        raise ValueError(f"non-neutral mixture: {charge:g} e")
    return dict(
        input="\n".join(lines) + "\n",
        command="packmol < packmol.inp",
        molecules="\n".join(molecules) + "\n",
        nominal_mol_L=molarity,
        counts=counts,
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
            "-box",
            *map(str, box),
        ],
        execution_performed=False,
    )


def topology_check(coordinate, topology, recipe=None):
    import hashlib

    from openmm import NonbondedForce, XmlSerializer, unit
    from openmm.app import GromacsGroFile, GromacsTopFile

    gro = GromacsGroFile(coordinate)
    vectors = gro.getPeriodicBoxVectors()
    if vectors is None or any(
        v[i].value_in_unit(unit.nanometer) <= 0 for i, v in enumerate(vectors)
    ):
        raise ValueError("missing positive periodic cell")
    top = GromacsTopFile(topology, periodicBoxVectors=vectors)
    if [a.name for a in top.topology.atoms()] != gro.atomNames:
        raise ValueError("coordinate and topology atom count or names differ")
    system = top.createSystem(rigidWater=False)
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
    for name, count in top._molecules:
        size = len(top._moleculeTypes[name].atoms)
        if count <= 0 or not size:
            raise ValueError("invalid molecule count or size")
        counts[name] = counts.get(name, 0) + count
        charges[name] = sum(
            forces[0].getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
            for i in range(offset, offset + size)
        )
        offset += size * count
    if offset != system.getNumParticles():
        raise ValueError("molecule sizes do not cover system particles")
    if recipe:
        plan = packing(recipe, coordinate)
        if list(plan["counts"].items()) != list(top._molecules):
            raise ValueError("Packmol and topology molecule order or counts differ")
        for row in recipe["components"]:
            if not math.isclose(charges[row["name"]], row["charge_e"], abs_tol=1e-4):
                raise ValueError(f"charge mismatch for {row['name']}")
        for axis, vec in enumerate(vectors):
            if any(
                not math.isclose(v, recipe["box_nm"][axis] if axis == j else 0.0, abs_tol=1e-5)
                for j, v in enumerate(vec.value_in_unit(unit.nanometer))
            ):
                raise ValueError("Packmol and GRO cells differ")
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
    charge = sum(
        forces[0].getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
        for i in range(system.getNumParticles())
    )
    if not math.isfinite(charge) or abs(charge) > 1e-4:
        raise ValueError(f"check net charge {charge} e")
    return dict(
        particles=system.getNumParticles(),
        system_sha256=hashlib.sha256(XmlSerializer.serialize(system).encode()).hexdigest(),
        fingerprint_scope="Resolved preflight System XML only, excludes integrator and checkpoint",
        molecule_counts=counts,
        molecule_charges_e=charges,
        net_charge_e=charge,
        forces=[type(f).__name__ for f in system.getForces()],
        energy_evaluated=False,
    )
