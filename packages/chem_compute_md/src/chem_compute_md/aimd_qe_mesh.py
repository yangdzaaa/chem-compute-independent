"""Compare sealed, like-occupation PWscf single points, not MD frame energies."""

import hashlib
import json
import math
import re
from collections import Counter
from io import StringIO

import numpy as np
from ase.io.espresso import read_espresso_in, read_fortran_namelist, units

from .aimd_qe_checkpoint import NATIVE_XML, POSITION_TOLERANCE, parse_qe_xml, structure


def _verified(raw, sample, frame, energy, width):
    root, status = parse_qe_xml(raw, single_point=True)
    output = root.find("output")
    if (
        status != 0 or output is None or root.get("Units") != "Hartree atomic units"
        or root.findtext("input/control_variables/calculation") != "scf"
        or output.findtext("band_structure/occupations_kind") != ("fixed" if width is None else "smearing")
        or output.findtext("convergence_info/scf_conv/convergence_achieved") != "true"
        or frame.scf_status != "converged" or energy is None
    ):
        raise ValueError("QE single point lacks matched converged occupation evidence")
    if width is not None:
        if root.findtext("input/bands/occupations") != "smearing":
            raise ValueError("QE XML did not confirm smearing")
        # QEXSD writes both widths in Hartree, unlike the PWscf input card (Ry).
        for node in (root.find("input/bands/smearing"), output.find("band_structure/smearing")):
            if (
                node is None or node.text != "gaussian"
                or not math.isclose(2 * float(node.get("degauss", "nan")), width)
            ):
                raise ValueError("QE XML did not confirm Gaussian occupation width")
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
    # For these spin-unpolarized decks weights include a factor of two for spin.
    weights = np.array([float(p.get("weight", "")) for p in points])
    if (
        len(np.unique(np.rint(indices) % mesh, axis=0)) != len(points)
        or not np.all(weights > 0)
        or not math.isclose(float(weights.sum()), 2, abs_tol=1e-8)
    ):
        raise ValueError("QE XML has duplicate k points or inconsistent weights")
    result = dict(xml_total_energy_hartree=native, irreducible_kpoints=len(points))
    if sample.get("nosym"):
        # Without crystal symmetry only time-reversed pairs may share a weight.
        # Verify full coverage without allocating the potentially huge requested grid.
        if root.findtext("input/symmetry_flags/nosym") != "true":
            raise ValueError("QE XML does not confirm nosym for the transferred grid")
        rows = np.rint(indices).astype(np.int64)
        covered = set(map(tuple, rows % mesh))
        inverse = list(map(tuple, (-rows - offsets) % mesh))
        multiplicities = np.array([1 if partner in covered else 2 for partner in inverse])
        count = len(covered.union(inverse))
        if count != math.prod(mesh) or not np.allclose(weights * count, 2 * multiplicities, rtol=0, atol=1e-8):
            raise ValueError("QE XML weights do not cover the transferred grid")
        result.update(verified_full_grid_points=count)
    return result


def mesh_evidence(protocol, frame, raw, series):
    sampling = protocol.method.sampling(protocol.geometry.periodic_boundary_flags)
    width = getattr(protocol.method, "gaussian_smearing_ry", None)
    energy = frame.thermo.get("potential_ev" if width is None else "electronic_free_energy_ev")
    report = dict(
        declared_sampling=sampling,
        periodic_boundary_flags=protocol.geometry.periodic_boundary_flags or [True] * 3,
        atom_count=len(frame.symbols), scf=frame.scf_status, total_energy_ev=energy,
        energy_basis="fixed_occupation_total_per_cell" if width is None else "gaussian_smearing_free_energy_per_cell",
        series_sha256=series, verification="stdout_only",
    )
    if width is not None:
        report.update(gaussian_smearing_ry=width, electronic_free_energy_ev=energy)
    if raw is not None:
        try:
            report.update(_verified(raw, sampling, frame, energy, width), verification="xml_and_stdout")
        except ValueError as exc:
            report.update(verification="unverified", diagnostic=str(exc))
    return report


def _paired(current, prior, reference, *, allow_stdout=False):
    result = dict(
        status="incomparable", reference=reference.model_dump(mode="json", exclude={"kind"}),
        current_receipt_sha256=current.get("receipt_sha256"),
        scientific_qualification="not_evaluated",
    )
    if prior.get("receipt_sha256") != reference.receipt_sha256:
        return result | dict(reason="reference_receipt_unavailable_or_changed")
    for name, record in (("current", current), ("reference", prior)):
        if record.get("state") != "finished" or record.get("engine") != "qe" or record.get("task") != "single_point":
            return result | dict(reason=f"{name}_not_a_verified_qe_single_point")
        point = record.get("parsed_trajectory", {}).get("qe_single_point")
        if not point or not (
            (point.get("verification") == "xml_and_stdout" and NATIVE_XML in record["output_artifacts"])
            or (allow_stdout and point.get("verification") == "stdout_only")
        ):
            return result | dict(reason=f"{name}_missing_verified_xml")
        result[name + "_point"] = point
    a, b = result["current_point"], result["reference_point"]
    if any(a.get(key) != b.get(key) for key in ("energy_basis", "gaussian_smearing_ry")):
        return result | dict(reason="occupation_settings_changed")
    return result


def compare_meshes(current, prior, reference):
    result = _paired(current, prior, reference)
    if "reason" in result:
        return result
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


def _configuration(record, raw):
    """Bind the original fixed-cell input, not the mutable source or rounded stdout."""
    artifacts = record["output_artifacts"]
    digest = hashlib.sha256(raw).hexdigest()
    if artifacts["aimd.in"]["sha256"] != digest:
        raise ValueError("input_deck_changed")
    text = raw.decode("utf-8")
    atoms = read_espresso_in(StringIO(text))
    system = read_fortran_namelist(StringIO(text))[0]["system"]
    header, marker, rows = text.partition("ATOMIC_POSITIONS angstrom\n")
    # The local writer ends with unconstrained positions. Everything else
    # (including cutoffs, occupations, species cards and grid) stays identical.
    if not marker or len(rows.strip().splitlines()) != len(atoms) or any(
        len(row.split()) != 4 for row in rows.strip().splitlines()
    ):
        raise ValueError("unsupported_single_point_deck")
    symbols = atoms.get_chemical_symbols()
    potentials = {name: artifacts[name]["sha256"] for name in sorted({s + ".upf" for s in symbols})}
    return dict(
        run_id=record["run_id"], attempt=record["attempt"], input_deck_sha256=digest,
        source_poscar_sha256=record.get("qe_source_mobility", {}).get("source_poscar_sha256"),
        symbols=symbols, positions_angstrom=atoms.positions.tolist(), cell_angstrom=atoms.cell.tolist(),
        composition=dict(Counter(symbols)), potential_sha256=potentials,
        input_cutoffs_ry={key: system[key] for key in ("ecutwfc", "ecutrho") if key in system},
        non_position_input_sha256=hashlib.sha256(header.encode()).hexdigest(),
        version=record["reported_version"], executable_sha256=record["executable"]["sha256"],
    )


def force_validation_frame(record, review, raw):
    """Supply the DFT side of campaign validation, never a model-side atom map."""
    point = record["parsed_trajectory"].get("qe_single_point") or {}
    if (review["status"] != "observed" or review["scf"] != "converged"
            or review["site_label_check"] != "matched"
            or point.get("scf") != "converged"
            or point.get("verification") not in ("xml_and_stdout", "stdout_only")):
        raise ValueError("unconfirmed_single_point_forces")
    if (review.get("mobility_status") != "source_selective_dynamics_only"
            or review["periodic_boundary_flags"] != point["periodic_boundary_flags"]):
        raise ValueError("no_verified_source_mask_for_constraint_comparison")
    config = _configuration(record, raw)
    sections, _ = read_fortran_namelist(StringIO(raw.decode()))
    system = sections["system"]
    if (system.get("occupations") != "fixed" or system.get("nspin", 1) != 1
            or system.get("noncolin") or system.get("tot_charge", 0) != 0 or "assume_isolated" in system):
        raise ValueError("unsupported_local_scf_state")
    atoms = review["atoms"]
    if (config["symbols"] != [a["symbol"] for a in atoms]
            or any(i != a["atom_index"] for i, a in enumerate(atoms))):
        raise ValueError("force_atom_order_mismatch")
    settings = {key: config[key] for key in (
        "non_position_input_sha256", "potential_sha256", "version", "executable_sha256",
    )}
    # This validation export requires fixed occupations, default neutral nspin=1,
    # and 3D periodic electrostatics even when sampling a slab with vacuum.
    return dict(
        geometry=dict(
            species=config["symbols"], positions_angstrom=config["positions_angstrom"],
            cell_angstrom=config["cell_angstrom"], pbc=[True] * 3,
        ),
        active_mask=[a["selective_free_direct"] for a in atoms], mask_basis="direct",
        forces_ev_per_angstrom=[a["force_ev_per_angstrom"] for a in atoms],
        force_unit="eV/angstrom", force_basis="raw", converged=True,
        charge=0, magnetic_state="unpolarized", occupations="fixed",
        settings_hash=hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest(),
        observation_id="scf", artifact_sha256=record["output_artifacts"]["stdout.log"]["sha256"],
        receipt_sha256=record["receipt_sha256"], input_deck_sha256=config["input_deck_sha256"],
        source_poscar_sha256=config["source_poscar_sha256"],
        source_periodic_boundary_flags=point["periodic_boundary_flags"],
        scope="Same-frame forces only. Use the actual 3D periodic cell and independently map "
              "model atoms to these zero-based rows. Direct mask from source, not applied by PWscf.",
    )


def compare_configurations(current, prior, reference, read_deck):
    """Electronic ordering at fixed coordinates; no fragment reference or geometry relaxation."""
    result = _paired(current, prior, reference, allow_stdout=True)
    if "reason" in result:
        return result
    a, b = result["current_point"], result["reference_point"]
    if a.get("energy_basis") == "gaussian_smearing_free_energy_per_cell":
        return result | dict(reason="configuration_comparison_requires_fixed_occupations")
    for label, record, point in (("current", current, a), ("reference", prior, b)):
        if (
            point.get("scf") != "converged" or point.get("energy_basis") != "fixed_occupation_total_per_cell"
            or point.get("total_energy_ev") is None or not math.isfinite(point["total_energy_ev"])
        ):
            return result | dict(reason=f"{label}_energy_or_scf_unconfirmed")
        try:
            result[label + "_configuration"] = _configuration(record, read_deck(record))
        except (KeyError, ValueError, OSError, IndexError, StopIteration, AssertionError):
            return result | dict(reason=f"{label}_input_or_potential_unconfirmed")
    x, y = result["current_configuration"], result["reference_configuration"]
    for key in ("composition", "cell_angstrom", "potential_sha256", "version", "executable_sha256"):
        if x[key] != y[key]:
            return result | dict(reason=f"changed_{key}")
    if not a.get("periodic_boundary_flags") or a.get("periodic_boundary_flags") != b.get("periodic_boundary_flags"):
        return result | dict(reason="changed_physical_boundary")
    if any(a["declared_sampling"][key] != b["declared_sampling"][key] for key in ("mesh", "offsets")):
        return result | dict(reason="changed_grid_or_offsets")
    if x["non_position_input_sha256"] != y["non_position_input_sha256"]:
        return result | dict(reason="changed_non_position_settings")
    if x["input_deck_sha256"] == y["input_deck_sha256"]:
        return result | dict(reason="identical_input_geometry")

    # Do not subtract high-precision XML from rounded stdout.
    xml = a["verification"] == b["verification"] == "xml_and_stdout"
    delta = (
        (a["xml_total_energy_hartree"] - b["xml_total_energy_hartree"]) * units["Hartree"]
        if xml else a["total_energy_ev"] - b["total_energy_ev"]
    )
    lower = x if delta < 0 else y if delta > 0 else None
    return result | dict(
        status="compared", difference="current_minus_reference", delta_ev_per_cell=delta,
        lower_attempt=dict(run_id=lower["run_id"], attempt=lower["attempt"]) if lower else None,
        matched_conditions=["composition", "cell", "physical_boundary", "mesh_and_offsets",
                            "pseudopotentials", "non_position_deck", "executable_and_version"],
        energy_source="xml_hartree_checked_against_stdout" if xml else "stdout_ry",
        lower_electronic_energy="current" if delta < 0 else "reference" if delta > 0 else "tie",
        relative_ev_per_cell=dict(current=max(0.0, delta), reference=max(0.0, -delta)),
        scope="Numerical electronic energy ordering of the two supplied configurations only. "
              "Not an adsorption energy, relaxed stability, or a convergence assessment.",
    )


def _cutoff_binding(record, config, point, deck, xml):
    """Prove the per-pose deck stays identical apart from the two generated cutoff lines."""
    xml_hash = hashlib.sha256(xml).hexdigest()
    if (xml_hash != record["output_artifacts"][NATIVE_XML]["sha256"]
            or hashlib.sha256(deck).hexdigest() != config["input_deck_sha256"]):
        raise ValueError("changed source")
    root, status = parse_qe_xml(xml, single_point=True)
    if (status or root.get("Units") != "Hartree atomic units"
            or float(root.findtext("output/total_energy/etot") or "") != point["xml_total_energy_hartree"]):
        raise ValueError("unverified XML energy")
    for key in ("ecutwfc", "ecutrho"):
        expected = config["input_cutoffs_ry"][key]
        for path in ("input/basis/", "output/basis_set/"):
            nodes = root.findall(path + key)
            if len(nodes) != 1 or not math.isclose(2 * float(nodes[0].text or ""), expected, rel_tol=1e-12):
                raise ValueError("XML cutoff mismatch")
        # A standalone assignment only: never erase other settings sharing a line.
        pattern = rb"(?m)^[ \t]*" + key.encode() + rb"[ \t]*=[ \t]*[0-9.eE+\-]+[ \t]*$"
        deck, count = re.subn(pattern, key.encode(), deck)
        if count != 1:
            raise ValueError("unsupported cutoff line")
    return dict(
        input_except_cutoffs_sha256=hashlib.sha256(deck).hexdigest(), xml_sha256=xml_hash,
        input_deck_sha256=config["input_deck_sha256"], potential_sha256=config["potential_sha256"],
        version=config["version"],
    )


def _gap_row(pair, read_attempt, read_deck, read_xml=None):
    row = pair.model_dump(mode="json")
    records = {}
    for role in ("current", "reference"):
        pin = getattr(pair, role)
        try:
            record = read_attempt(pin)
        except (OSError, ValueError):
            return row | dict(reason=f"{role}_unreadable_attempt")
        if record.get("receipt_sha256") != pin.receipt_sha256:
            return row | dict(reason=f"{role}_receipt_unavailable_or_changed")
        if record.get("state") == "evidence_changed":
            return row | dict(reason=f"{role}_evidence_changed")
        records[role] = record
    comparison = compare_configurations(records["current"], records["reference"], pair.reference, read_deck)
    if read_xml:
        for role in records:
            if config := comparison.get(role + "_configuration"):
                row[role]["input_cutoffs_ry"] = config["input_cutoffs_ry"]
        if ("input_cutoffs_ry" in row["current"] and "input_cutoffs_ry" in row["reference"]
                and row["current"]["input_cutoffs_ry"] != row["reference"]["input_cutoffs_ry"]):
            return row | dict(reason="current_reference_cutoffs_differ")
    if "reason" in comparison:
        return row | dict(reason=comparison["reason"])
    if comparison["energy_source"] != "xml_hartree_checked_against_stdout":
        return row | dict(reason="missing_verified_xml")
    point = comparison["current_point"]
    grid = point["declared_sampling"]
    row.update(
        mesh=grid["mesh"], offsets=grid["offsets"], periodic_boundary_flags=point["periodic_boundary_flags"],
        input_cutoffs_ry=comparison["current_configuration"]["input_cutoffs_ry"],
        gap_mev_per_cell=1000 * comparison["delta_ev_per_cell"],
    )
    # Each side must retain its own geometry and method, not merely the same composition.
    for role in records:
        series = comparison[role + "_point"].get("series_sha256")
        if not series:
            return row | dict(reason=f"{role}_missing_series_identity")
        row[role].update(series_sha256=series, executable_sha256=records[role]["executable"]["sha256"])
        if read_xml:
            record = records[role]
            try:
                row[role].update(_cutoff_binding(
                    record, comparison[role + "_configuration"], comparison[role + "_point"],
                    read_deck(record), read_xml(record),
                ))
            except (KeyError, OSError, ValueError):
                return row | dict(reason=f"{role}_cutoff_evidence_unverified")
    return row


def compare_cutoff_pairs(scan, request, read_attempt, read_deck, read_xml):
    rows = [_gap_row(pair, read_attempt, read_deck, read_xml) for pair in scan.pairs]
    result = dict(
        axis="cutoff", status="unassessed", rows=rows, difference="current_minus_reference",
        energy_source="fixed_occupation_xml_hartree_checked_against_stdout",
        scientific_qualification="not_evaluated",
        scope="Second signed configuration gap minus first in meV/cell. Joint changes do not isolate either "
              "cutoff. One contrast is not a convergence test, error bound or stability verdict.",
    )
    anchor = scan.pairs[-1].current
    if (anchor.run_id, anchor.attempt) != (request.run_id, request.attempt):
        return result | dict(reason="last_current_must_match_status_attempt")
    if any("reason" in row for row in rows):
        return result | dict(reason="incomplete_or_inconsistent_pairs")
    a, b = rows
    for key in ("mesh", "offsets", "periodic_boundary_flags"):
        if a[key] != b[key]:
            return result | dict(reason=f"changed_{key}")
    for role in ("current", "reference"):
        for key in ("version", "executable_sha256", "potential_sha256", "input_except_cutoffs_sha256"):
            if a[role][key] != b[role][key]:
                return result | dict(reason=f"{role}_changed_{key}")
    changed = [k for k, v in a["input_cutoffs_ry"].items() if v != b["input_cutoffs_ry"][k]]
    if not changed:
        return result | dict(reason="unchanged_cutoffs")
    return result | dict(
        status="compared", changed_cutoffs=changed,
        contrast="joint" if len(changed) == 2 else changed[0] + "_only",
        gap_change_mev_per_cell=b["gap_mev_per_cell"] - a["gap_mev_per_cell"],
    )


def refinement_protocol(record, raw, upf_paths, series_identity, mesh, targets):
    """Recover only a round-trippable local single point. Never infer the user's UPF paths."""
    from ase.io.espresso import get_atomic_species

    from .aimd_local_input import Protocol, render

    point = record["parsed_trajectory"]["qe_single_point"]
    sampling = point["declared_sampling"]
    source = _configuration(record, raw)
    if record.get("qe_source_mobility"):
        raise ValueError("reuse_original_vasp_geometry_to_preserve_source_map")
    if set(upf_paths) != set(source["potential_sha256"]):
        raise ValueError("provide_exact_upf_paths_for_sealed_species")
    cards = get_atomic_species(raw.decode().splitlines(), len(source["composition"]))
    kinds = {
        symbol: dict(mass_amu=mass, potential=dict(path=upf_paths[name],
                                                 sha256=source["potential_sha256"][name]))
        for symbol, mass, name in cards
    }
    flags = point["periodic_boundary_flags"]
    cutoffs = source["input_cutoffs_ry"]

    def build(mesh, cutoffs):
        if grid := sampling.get("vasp_kpoints"):
            settings = dict(vasp_kpoints=dict(grid, mesh=mesh))
        else:
            strategy = sampling["strategy"]
            settings = dict(kpoints=mesh, kpoints_strategy="gamma" if strategy == "gamma-only" else strategy)
        return Protocol(
            task="single_point", method_ref=record["ingest_segment"]["method_ref"],
            expected_version=record["reported_version"],
            geometry=dict(symbols=source["symbols"], positions_angstrom=source["positions_angstrom"],
                          cell_angstrom=source["cell_angstrom"], periodic_boundary_flags=flags),
            method=dict(engine="qe", kinds=kinds, cutoff_ry=cutoffs["ecutwfc"],
                        density_cutoff_ry=cutoffs["ecutrho"], **settings),
        )

    old = build(sampling["mesh"], cutoffs)
    if render(old)[0].encode() != raw or series_identity(old, mesh_series=True) != point["series_sha256"]:
        raise ValueError("original_protocol_required_for_exact_replay")
    refined = build(mesh, targets or cutoffs)
    if refined.method.sampling(flags)["offsets"] != sampling["offsets"]:
        raise ValueError("refinement_would_change_grid_offsets")
    return refined


def _gap_followup(rows, tolerance):
    """Earliest possible passing window when appending pairs, without predicting any energy."""
    # Any older outlier still inside the terminal window prevents a pass.
    keep = min(3, len(rows))
    while keep > 1:
        gaps = [row["gap_mev_per_cell"] for row in rows[-keep:]]
        if max(gaps) - min(gaps) <= tolerance:
            break
        keep -= 1
    latest = rows[-1]
    return dict(
        mesh_followup=dict(
            minimum_additional_pairs=3 - keep,
            reusable_tail_rows_1based=list(range(len(rows) - keep + 1, len(rows) + 1)),
            next_check=(
                "No more pairs required by this local rule." if keep == 3 else
                "Look for archived denser pairs first. Extend one pair at a time from the last mesh; "
                "keep both poses, cutoffs, offsets and vacuum sampling fixed. Recheck after each pair."
            ),
            scope="Lower bound for appending to this sequence, not guaranteed convergence or a job count. "
                  "Each pair needs both configurations on one common grid. Spread is not an error bound.",
        ),
        cutoff_review=dict(
            status="not_tested", baseline_row_1based=len(rows),
            input_cutoffs_ry=latest["input_cutoffs_ry"],
            next_check="For cutoff sensitivity, reuse the baseline pair and look for one higher-cutoff pair "
                       "on that same mesh with unchanged poses, offsets, potentials and other settings. "
                       "Compare signed gaps separately; do not append to the mesh scan. A single contrast "
                       "does not prove cutoff convergence.",
        ),
    )


def compare_gap_scan(scan, request, read_attempt, read_deck):
    """Local check on supplied pairs only. Never skip failed entries or sort the user's sequence."""
    rows = [_gap_row(pair, read_attempt, read_deck) for pair in scan.pairs]
    result = dict(
        rows=rows, difference="current_minus_reference", tolerance_mev_per_cell=scan.tolerance_mev_per_cell,
        status="unassessed", target_met=None, scientific_qualification="not_evaluated",
        energy_source="fixed_occupation_xml_hartree_checked_against_stdout",
        scope="Range of the last three signed fixed-occupation gaps (meV per cell) on supplied meshes only. "
              "Not global convergence, independent axis convergence, adsorption energy or a site recommendation.",
    )
    anchor = scan.pairs[-1].current
    if (anchor.run_id, anchor.attempt) != (request.run_id, request.attempt):
        return result | dict(reason="last_current_must_match_status_attempt")
    previous = None
    for row in rows:
        if "reason" in row:
            previous = None
            continue
        mesh, offsets = row["mesh"], row["offsets"]
        if any(not active and (n != 1 or shift != 0)
               for active, n, shift in zip(row["periodic_boundary_flags"], mesh, offsets, strict=True)):
            row.update(reason="invalid_vacuum_sampling")
            previous = None
            continue
        if previous:
            if row["input_cutoffs_ry"] != previous["input_cutoffs_ry"]:
                row.update(reason="changed_input_cutoffs")
            elif any(row[role][key] != previous[role][key] for role in ("current", "reference")
                     for key in ("series_sha256", "executable_sha256")):
                row.update(reason="changed_pose_method_boundary_or_executable")
            elif offsets != previous["offsets"]:
                row.update(reason="changed_grid_offsets")
            elif any(a < b for a, b in zip(mesh, previous["mesh"], strict=True)) or mesh == previous["mesh"]:
                row.update(reason="not_strict_mesh_refinement")
            else:
                row.update(drift_mev_per_cell=row["gap_mev_per_cell"] - previous["gap_mev_per_cell"])
        previous = row
    if any("reason" in row for row in rows):
        return result | dict(reason="incomplete_or_inconsistent_pairs")
    result.update(_gap_followup(rows, scan.tolerance_mev_per_cell))
    if len(rows) < 3:
        return result | dict(reason="need_three_paired_meshes")
    window = rows[-3:]
    gaps = [row["gap_mev_per_cell"] for row in window]
    spread = max(gaps) - min(gaps)
    axes = [axis for axis, a, b in zip("abc", window[0]["mesh"], window[-1]["mesh"], strict=True) if a < b]
    return result | dict(
        status="assessed", target_met=spread <= scan.tolerance_mev_per_cell,
        last_three_range_mev_per_cell=spread, last_three_refined_axes=axes,
    )
