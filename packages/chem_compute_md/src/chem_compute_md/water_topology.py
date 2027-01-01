"""New rigid pure-water inputs from an explicitly identified OpenMM model."""

from __future__ import annotations

import io
import os
from pathlib import Path

from .solution import _file_stamp, _verified_digest, check_gro_numbers

MODELS = ("spce.xml", "tip3p.xml")


def _template(model):
    """Ask the installed ForceField for one rigid molecule in MD units."""
    import openmm as mm
    from openmm import app, unit

    if model not in MODELS:
        raise ValueError("select the exact OpenMM water XML; otherwise supply your own TOP")
    xml = Path(app.__file__).parent / "data" / model
    stamp = _file_stamp(xml)
    topology = app.Topology()
    residue = topology.addResidue("HOH", topology.addChain())
    oxygen = topology.addAtom("O", app.element.oxygen, residue)
    for name in ("H1", "H2"):
        topology.addBond(oxygen, topology.addAtom(name, app.element.hydrogen, residue))
    system = app.ForceField(str(xml)).createSystem(topology, rigidWater=True)
    (force,) = (f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    particles = []
    for i in range(3):
        values = (system.getParticleMass(i), *force.getParticleParameters(i))
        particles.append(tuple(v.value_in_unit_system(unit.md_unit_system) for v in values))
    lengths = {}
    for i in range(system.getNumConstraints()):
        a, b, distance = system.getConstraintParameters(i)
        lengths[tuple(sorted((a, b)))] = distance.value_in_unit(unit.nanometer)
    if particles[1] != particles[2] or lengths[0, 1] != lengths[0, 2]:
        raise ValueError("expected symmetric rigid water")
    return dict(
        openmm_version=mm.__version__,
        model=model,
        xml_sha256=_verified_digest(xml, stamp),
        oh_nm=lengths[0, 1],
        hh_nm=lengths[1, 2],
    ), particles


def _render(template, particles, count):
    # GROMACS 2025.2 topology-file-formats: Lorentz-Berthelot, SETTLE and
    # explicit intramolecular exclusions; no bonds, angles or 1-4 terms.
    types, atoms = [], []
    for i, (name, (mass, charge, sigma, epsilon)) in enumerate(
        zip(("OW", "HW1", "HW2"), particles, strict=True), 1
    ):
        symbol = name[:2]
        if i < 3:
            types.append(f"{symbol} {8 if i == 1 else 1} {mass} 0.0 A {sigma} {epsilon}")
        atoms.append(f"{i} {symbol} 1 SOL {name} 1 {charge} {mass}")
    lines = [
        "[ defaults ]",
        "1 2 no",
        "[ atomtypes ]",
        *types,
        "[ moleculetype ]",
        "SOL 2",
        "[ atoms ]",
        *atoms,
        "[ settles ]",
        f"1 1 {template['oh_nm']} {template['hh_nm']}",
        "[ exclusions ]",
        "1 2 3",
        "2 1 3",
        "3 1 2",
        "[ system ]",
        f"Rigid water from OpenMM {template['model']}",
        "[ molecules ]",
        f"SOL {count}",
    ]
    return ("\n".join(lines) + "\n").encode()


def _coordinates(path, template, discard):
    import numpy as np
    from openmm import app, unit

    if path.suffix.lower() != ".gro" or not path.is_file():
        raise ValueError("expected a single GRO file")
    stamp = _file_stamp(path)
    raw = path.read_bytes()
    check_gro_numbers(io.BytesIO(raw))
    try:
        gro = app.GromacsGroFile(str(path))
    except Exception as exc:  # OpenMM raises plain Exception for malformed GRO lines.
        raise ValueError("invalid GRO frame") from exc
    lines = raw.splitlines()
    n = len(gro.atomNames)
    if not n or n % 3 or gro.getNumFrames() != 1 or len(lines) != n + 3 or int(lines[1]) != n:
        raise ValueError("expected one complete three-site water frame")
    cell = np.asarray(gro.getPeriodicBoxVectors().value_in_unit(unit.nanometer))
    box = cell.diagonal()
    if (
        any(float(x) != 0 for x in lines[-1].split()[3:])
        or not np.isfinite(cell).all()
        or not np.array_equal(cell, np.diag(box))
        or min(box) <= 2 * template["hh_nm"]
    ):
        raise ValueError("expected a finite orthorhombic box larger than twice H-H")
    names = gro.atomNames[:3]
    residue = gro.residueNames[0]
    if residue not in ("SOL", "HOH", "WAT") or names not in (
        ["O", "H1", "H2"],
        ["OW", "HW1", "HW2"],
    ):
        raise ValueError("expected pure water SOL/HOH/WAT in O H1 H2 or OW HW1 HW2 order")
    if gro.atomNames != names * (n // 3) or gro.residueNames != [residue] * n:
        raise ValueError("inconsistent water names or non-water atoms; supply a complete TOP")
    ids = np.array(gro.residueIds).reshape(-1, 3)
    if (ids != ids[:, :1]).any() or (np.diff(ids[:, 0]) == 0).any():
        raise ValueError("expected one three-atom water per residue")
    xyz = gro.getPositions(asNumpy=True).value_in_unit(unit.nanometer).reshape(-1, 3, 3)
    delta = xyz[:, [1, 2, 2]] - xyz[:, [0, 0, 1]]
    delta -= box * np.rint(delta / box)
    errors = np.abs(
        np.linalg.norm(delta, axis=2) - [template["oh_nm"], template["oh_nm"], template["hh_nm"]]
    )
    # Rounding two positions to 0.001 nm contributes at most sqrt(3)*0.001 nm.
    if not np.isfinite(errors).all() or errors.max() > 0.002:
        raise ValueError(
            "water geometry differs from selected rigid model by >0.002 nm; check force field and atom order"
        )
    rows = lines[2:-1]
    widths = {len(row.rstrip()) for row in rows}
    if widths not in ({44}, {68}) or any(
        row[24:25] != b"." or row[32:33] != b"." or row[40:41] != b"." for row in rows
    ):
        raise ValueError("expected standard 8.3 GRO positions and optional 8.4 velocities")
    velocities = widths == {68}
    if velocities and not discard:
        raise ValueError(
            "velocities present: set discard_velocities=true explicitly for a new start only"
        )
    output = [b"Rigid water - new positions only", str(n).encode()]
    for i, row in enumerate(rows):
        name = ("OW", "HW1", "HW2")[i % 3]
        output.append(row[:5] + f"SOL  {name:>5}".encode() + row[15:44])
    output.append(lines[-1])
    return b"\n".join(output) + b"\n", dict(
        coordinate_sha256=_verified_digest(path, stamp),
        molecules=n // 3,
        box_nm=box.tolist(),
        max_distance_error_nm=float(errors.max()),
        velocities_discarded=velocities,
    )


def prepare_water(arguments):
    folder = arguments["destination"]
    if not folder or Path(folder).name != folder or folder in (".", ".."):
        raise ValueError("destination must be one new directory name under the evidence root")
    template, particles = _template(arguments["model"])
    gro, info = _coordinates(
        Path(arguments["coordinate"]), template, arguments.get("discard_velocities") is True
    )
    top = _render(template, particles, info["molecules"])
    manifest = dict(
        schema_version="chem.compute.md.rigid-water.v1",
        **template,
        **info,
        file_sha256={},
        qualification_boundary="New positions only, not a restart. Geometry cannot establish source model identity or equilibration.",
    )
    if arguments.get("execute") is not True:
        return dict(status="PREVIEW", **manifest)
    from .aimd_sampling_export import _write_new_bundle

    root = os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT")
    if not root:
        raise ValueError("set CHEM_COMPUTE_EVIDENCE_ROOT for local export")
    destination = Path(root).resolve(strict=True) / folder
    files = [("water.gro", gro), ("water.top", top)]
    path = _write_new_bundle(destination, files, manifest)
    return dict(
        status="PASS",
        **manifest,
        manifest_path=path,
        preflight_inputs=dict(
            system_asset_ref=path,
            box_ref=str(destination / "water.gro"),
            force_field_ref=template["model"],
            coordinate_ref=str(destination / "water.gro"),
            topology_ref=str(destination / "water.top"),
            backend_profile_ref="gromacs",
            parameters=dict(openmm_check=True),
        ),
    )
