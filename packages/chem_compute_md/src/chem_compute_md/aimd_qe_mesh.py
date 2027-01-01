"""Compare sealed, fixed-occupation PWscf single points, not MD frame energies."""

import math

import numpy as np
from ase.io.espresso import units

from .aimd_qe_checkpoint import NATIVE_XML, POSITION_TOLERANCE, parse_qe_xml, structure


def _verified(raw, sample, frame, energy):
    root, status = parse_qe_xml(raw, single_point=True)
    output = root.find("output")
    if (
        status != 0 or output is None or root.get("Units") != "Hartree atomic units"
        or root.findtext("input/control_variables/calculation") != "scf"
        or output.findtext("band_structure/occupations_kind") != "fixed"
        or output.findtext("convergence_info/scf_conv/convergence_achieved") != "true"
        or frame.scf_status != "converged" or energy is None
    ):
        raise ValueError("QE single point lacks matched converged fixed-occupation evidence")
    atoms, alat = structure(output)
    if (
        tuple(atoms.symbols) != frame.symbols
        or not np.allclose(atoms.cell, frame.cell, rtol=0, atol=POSITION_TOLERANCE)
        or not np.allclose(atoms.positions, frame.positions, rtol=0, atol=POSITION_TOLERANCE)
    ):
        raise ValueError("QE XML geometry disagrees with the input-checked stdout frame")
    native = float(output.findtext("total_energy/etot") or "")
    if not math.isclose(native * units["Hartree"], energy, rel_tol=0, abs_tol=2e-7):
        raise ValueError("QE XML Hartree and stdout Ry energies disagree")

    mesh, offsets = sample["mesh"], sample["offsets"]
    if sample["card"] == "gamma":
        if output.findtext("basis_set/gamma_only") != "true":
            raise ValueError("QE XML did not confirm Gamma-only sampling")
    else:
        for grid in (
            root.find("input/k_points_IBZ/monkhorst_pack"),
            output.find("band_structure/starting_k_points/monkhorst_pack"),
        ):
            if grid is None or [
                int(grid.get(key, "")) for key in ("nk1", "nk2", "nk3", "k1", "k2", "k3")
            ] != mesh + offsets:
                raise ValueError("QE XML grid disagrees with the prepared mesh or offsets")
    points = output.findall("band_structure/ks_energies/k_point")
    if (
        not 1 <= len(points) <= math.prod(mesh)
        or len(points) != int(output.findtext("band_structure/nks") or "")
    ):
        raise ValueError("QE XML lacks a complete irreducible k-point list")
    # QEXSD k points are Cartesian in 2π/alat. Project onto each lattice vector.
    xyz = np.array([[float(x) for x in (p.text or "").split()] for p in points])
    indices = xyz @ atoms.cell.array.T / (alat * units["Bohr"]) * mesh - np.array(offsets) / 2
    if not np.isfinite(indices).all() or not np.allclose(indices, np.rint(indices), rtol=0, atol=1e-7):
        raise ValueError("QE XML contains an off-grid k point")
    # For these closed-shell decks weights include a factor of two for spin.
    weights = np.array([float(p.get("weight", "")) for p in points])
    if (
        len(np.unique(np.rint(indices) % mesh, axis=0)) != len(points)
        or not np.all(weights > 0)
        or not math.isclose(float(weights.sum()), 2, abs_tol=1e-8)
    ):
        raise ValueError("QE XML has duplicate k points or inconsistent weights")
    return dict(xml_total_energy_hartree=native, irreducible_kpoints=len(points))


def mesh_evidence(protocol, frame, raw, series):
    sampling = protocol.method.sampling(protocol.geometry.periodic_boundary_flags)
    energy = frame.thermo.get("potential_ev")
    report = dict(
        declared_sampling=sampling,
        periodic_boundary_flags=protocol.geometry.periodic_boundary_flags or [True] * 3,
        atom_count=len(frame.symbols), scf=frame.scf_status, total_energy_ev=energy,
        energy_basis="fixed_occupation_total_per_cell",
        series_sha256=series, verification="stdout_only",
    )
    if raw is not None:
        try:
            report.update(_verified(raw, sampling, frame, energy), verification="xml_and_stdout")
        except ValueError as exc:
            report.update(verification="unverified", diagnostic=str(exc))
    return report


def compare_meshes(current, prior, reference):
    result = dict(
        status="incomparable", reference=reference.model_dump(mode="json"),
        current_receipt_sha256=current.get("receipt_sha256"),
        scientific_qualification="not_evaluated",
    )
    if prior.get("receipt_sha256") != reference.receipt_sha256:
        return result | dict(reason="reference_receipt_unavailable_or_changed")
    for name, record in (("current", current), ("reference", prior)):
        if record.get("state") != "finished" or record.get("engine") != "qe" or record.get("task") != "single_point":
            return result | dict(reason=f"{name}_not_a_verified_qe_single_point")
        point = record.get("parsed_trajectory", {}).get("qe_single_point")
        if not point or point.get("verification") != "xml_and_stdout" or NATIVE_XML not in record["output_artifacts"]:
            return result | dict(reason=f"{name}_missing_verified_xml")
        result[name + "_point"] = point
    a, b = result["current_point"], result["reference_point"]
    if a["series_sha256"] != b["series_sha256"] or current["executable"]["sha256"] != prior["executable"]["sha256"]:
        return result | dict(reason="structure_boundary_method_or_executable_changed")
    if all(a["declared_sampling"][key] == b["declared_sampling"][key] for key in ("mesh", "offsets")):
        return result | dict(reason="same_grid_and_offsets")
    delta = (a["xml_total_energy_hartree"] - b["xml_total_energy_hartree"]) * units["Hartree"]
    return result | dict(
        status="compared", difference="current_minus_reference",
        delta_ev_per_cell=delta, delta_mev_per_atom=1000 * delta / a["atom_count"],
        scope="One fixed-geometry energy difference, not a convergence test for forces or other observables.",
    )
