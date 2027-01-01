"""Fixed-cell NEB restart and diagnostics. Only printed optimizer forces assess a band."""
import hashlib
import io
import math
from collections.abc import Callable
from itertools import pairwise
from typing import TYPE_CHECKING, Any

from chem_compute_vasp.calculation_analysis import incar_values
from chem_compute_vasp.force_metrics import ForceMetrics, poscar_mask_text
from chem_compute_vasp.neb_band_reader import _table, tangent_projection
from chem_compute_vasp.neb_progress import electronic_stop
from chem_compute_vasp.walltime_monitor import parse_outcar_loop_seconds

if TYPE_CHECKING:
    from ase import Atoms

    Structure = tuple[Atoms, tuple[tuple[bool, bool, bool], ...]]


def _structure(text: str) -> "Structure":
    import numpy as np
    from ase.io.vasp import read_vasp_configuration

    mask = poscar_mask_text(text, project_lattice=True)
    read: Callable[[io.StringIO], Atoms] = read_vasp_configuration
    atoms = read(io.StringIO(text))
    if (len(atoms) != len(mask) or not np.isfinite(atoms.positions).all()
            or not np.isfinite(atoms.cell.array).all() or atoms.cell.volume <= 0):
        raise ValueError("neb_geometry_invalid")
    return atoms, mask


def check_terminal_geometry(image, row, atoms):
    import numpy as np
    from ase.geometry import find_mic

    if row.get("terminal_positions") is None:
        return
    observed = np.asarray(row["terminal_positions"], dtype=float)
    # The norm of half a unit in each of three five-place Cartesian coordinates.
    if (observed.shape != atoms.positions.shape or not np.isfinite(observed).all()
            or np.max(find_mic(observed - atoms.positions, atoms.cell)[1]) > 9e-6):
        raise ValueError("neb_restart_contcar_frame_mismatch:"+image)


def restart_path(snapshot, expected_step):
    import numpy as np

    from chem_compute_vasp.modeling.adapters import snapshot_from_ase
    from chem_compute_vasp.modeling.common import LocalModelCandidate
    from chem_compute_vasp.modeling.neb import NebInterpolationRequest
    from chem_compute_vasp.modeling.neb_path import build_neb_candidate_path

    images = snapshot["images"]
    reference, flags = _structure(images["00"]["poscar"])
    if any(len(set(row)) != 1 for row in flags):
        raise ValueError("neb_restart_partial_constraints_unsupported")
    fixed = [i for i, row in enumerate(flags) if not any(row)]
    count = len(images)-2
    request_id = f"neb-restart-step-{expected_step}"

    def image_structure(image, name):
        row = images[image]
        internal = 0 < int(image) <= count
        if internal and row["history"][-1]["step"] != expected_step:
            raise ValueError("neb_restart_ionic_step_mismatch:"+image)
        for source in (("poscar", "contcar") if internal else ("poscar",)):
            atoms, mask = _structure(row[source])
            if mask != flags:
                raise ValueError("neb_restart_constraint_mismatch:"+image)
            if (not np.array_equal(atoms.numbers, reference.numbers)
                    or not np.allclose(atoms.cell.array, reference.cell.array, rtol=0, atol=1e-8)):
                raise ValueError("neb_restart_atom_order_or_cell_mismatch:"+image)
            if fixed:
                # Native VASP images are periodic along all three cell vectors.
                # Retain any residual displacement for the path's own drift check.
                delta = atoms.positions[fixed] - reference.positions[fixed]
                shift = np.rint(atoms.cell.scaled_positions(delta)) @ atoms.cell.array
                if not np.allclose(delta, shift, rtol=0, atol=1e-6):
                    raise ValueError("neb_restart_fixed_atom_moved:"+image)
            if source == "contcar":
                check_terminal_geometry(image, row, atoms)
            if fixed:
                atoms.positions[fixed] -= shift
        return snapshot_from_ase(atoms, structure_id=name, constraints=(tuple(fixed),) if fixed else ())

    request = NebInterpolationRequest(
        request_id=request_id, initial_structure=image_structure("00", request_id+".initial"),
        final_structure=image_structure(f"{count+1:02d}", request_id+".final"),
        intermediate_image_count=count,
    )
    candidates = []
    for i in range(1, count+1):
        image = f"{i:02d}"
        structure = image_structure(image, request_id+".restart-"+image)
        candidates.append(LocalModelCandidate.issue(
            candidate_id=structure.structure_id+".candidate", operation="neb_contcar_restart",
            algorithm_id="vasp.contcar", algorithm_version="1", decision_context=None,
            source_structure_ref=request.initial_structure.structure_id, structure=structure,
            input_payload=request.model_dump(mode="json", exclude={"decision_context"}),
            metadata={"image_id": image, "ionic_step": expected_step,
                      "contcar_sha256": hashlib.sha256(images[image]["contcar"].encode()).hexdigest()},
        ))
    return build_neb_candidate_path(request, tuple(candidates), from_contcar=True)


def _project(row, image, tags, top_atoms, structure):
    # Standard NEB: F + (spring_parallel - F_parallel) * unit_tangent.
    # Never infer CI or DNEB contributions from the standard projection.
    frame = image["frame"]
    atoms, mask = structure
    forces = _table(frame.partition("\n")[2], 6, len(atoms))
    row["raw_max_ev_per_ang"] = max(math.hypot(*f) for f in forces)
    if any(tags.get(k, "").strip(".").upper().startswith("T") for k in ("LCLIMB", "LDNEB", "LNEBCELL")):
        return "unsupported_neb_variant"
    if frame.count("NEB: Tangent") != 1:
        return "tangent_unavailable"
    tangent_text = frame.partition("NEB: Tangent")[2]
    try:
        tangent = _table(tangent_text, 3, len(atoms))
    except ValueError:
        return "invalid_projection"
    values = tangent_projection(tangent_text)
    if values is None:
        return "projections_unavailable"
    spring, real = values
    norm = math.sqrt(sum(x*x for vector in tangent for x in vector))
    if not math.isfinite(spring-real) or abs(norm-1) > 1e-3:
        return "invalid_projection"
    # Agreement of the maximum alone cannot detect a common offset in both
    # projections. Account for five-place tangents and six-place forces.
    dot = rounding = 0.0
    for force, tau in zip(forces, tangent, strict=True):
        for x, t in zip(force, tau, strict=True):
            dot += x*t
            rounding += abs(x)*5e-6 + abs(t)*5e-7 + 2.5e-12
    if not math.isclose(dot, real, rel_tol=0, abs_tol=rounding + 5.1e-7):
        return "tangent_projection_mismatch"
    projected = [tuple(x+(spring-real)*t for x, t in zip(force, tau, strict=True))
                 for force, tau in zip(forces, tangent, strict=True)]
    metrics = ForceMetrics(mask, lattice=atoms.cell.array)
    norms = metrics.projected_norms(projected, atoms.cell.array)
    if not norms or not math.isclose(max(norms), row["optimizer_max_ev_per_ang"], abs_tol=5e-5):
        return "optimizer_mismatch"
    order = sorted((i for i, flags in enumerate(mask) if any(flags)), key=norms.__getitem__, reverse=True)
    row["atoms"] = [dict(atom_1based=i+1, element=atoms[i].symbol,
                         projected_ev_per_ang=norms[i], raw_ev_per_ang=math.hypot(*forces[i]))
                    for i in order[:top_atoms]]
    return "verified_against_optimizer_max"


def _aligned_history(rows):
    indexed = [{h["step"]: h for h in row["history"]} for row in rows]
    aligned = []
    for step in sorted(set.intersection(*(set(items) for items in indexed))):
        values = [items[step] for items in indexed]
        forces = [item.get("optimizer_max_ev_per_ang") for item in values]
        moments = [item["magnetization_mu_b"] for item in values]
        entry = {"step": step}
        if None not in forces:
            entry["max_optimizer_force_ev_per_ang"] = max(forces)
            if all(item.get("table_checked") and item["electronic_stop"] != "failure_reported"
                   for item in values):
                maximum = max(item["energy_ev"] for item in values)
                entry.update(
                    highest_internal_images=[row["image_id"] for row, item in zip(rows, values, strict=True)
                                             if item["energy_ev"] == maximum],
                    max_energy_ev=maximum,
                    electronic_markers_complete=all(item["electronic_stop"] == "ediff_reported" for item in values),
                    missing_tangent_projection=[row["image_id"] for row, item in zip(rows, values, strict=True)
                                                if not item["tangent_reported"]],
                )
            times = [item.get("ionic_loop_seconds") for item in values]
            if None not in times:
                shortest, longest = min(times), max(times)
                entry.update(step_min_seconds=shortest, step_max_seconds=longest,
                             slowest_images=[r["image_id"] for r, s in zip(rows, times, strict=True) if s == longest],
                             fastest_images=[r["image_id"] for r, s in zip(rows, times, strict=True) if s == shortest])
        if None not in moments:
            entry["magnetization_range_mu_b"] = [min(moments), max(moments)]
            if len(moments) > 1:
                jumps = [abs(b-a) for a, b in pairwise(moments)]
                peak = jumps.index(max(jumps))
                entry["max_neighbor_delta_mu_b"] = jumps[peak]
                entry["neighbor_images"] = [r["image_id"] for r in rows[peak:peak+2]]
        aligned.append(entry)
    return aligned


def _site_moments(rows, images, tags, selected, limit, structures, comparable):
    unsupported = any(tags.get(k, "").strip(".").upper().startswith("T") for k in ("LNONCOLLINEAR", "LSORBIT"))
    summary = dict(observed_images=[], missing_images=[], largest_step_change=None, largest_neighbor_change=None)

    def compare(key, symbols, before, after, **context):
        if before is None or after is None:
            return
        changes = [b-a for a, b in zip(before, after, strict=True)]
        i = max(range(len(changes)), key=lambda j: abs(changes[j]))
        if summary[key] is None or abs(changes[i]) > abs(summary[key]["delta_mu_b"]):
            summary[key] = dict(atom_1based=i+1, element=symbols[i], delta_mu_b=changes[i], **context)

    previous = None
    for row in rows:
        image_id = row["image_id"]
        image = images[image_id]
        local = row["local_moments"] = dict(status="unavailable", atoms=[])
        if unsupported or not row["history"] or not image.get("poscar"):
            if unsupported:
                local["status"] = "unsupported_spin_mode"
            summary["missing_images"].append(image_id)
            previous = None
            continue
        if image_id not in structures:
            local["status"] = "invalid_structure"
            summary["missing_images"].append(image_id)
            previous = None
            continue
        symbols = structures[image_id][0].get_chemical_symbols()
        steps = [h["step"] for h in row["history"]]
        tables = [image.get("moments", {}).get(str(step)) for step in steps]
        tables = [t if t and len(t) == len(symbols) else None for t in tables]
        current = tables[-1]
        prior = tables[-2] if len(steps) > 1 and steps[-2]+1 == steps[-1] else None
        neighbor = None
        if current is not None:
            local["status"] = "observed"
            summary["observed_images"].append(image_id)
            compare("largest_step_change", symbols, prior, current, image_id=image_id, steps=steps[-2:])
            if comparable and previous and previous[1] == steps[-1] and previous[2] == symbols:
                neighbor = previous[3]
                compare("largest_neighbor_change", symbols, neighbor, current,
                        images=[previous[0], image_id], step=steps[-1])
        else:
            summary["missing_images"].append(image_id)
        previous = (image_id, steps[-1], symbols, current)
        if selected:
            indices = [i-1 for i in selected]
            if any(i < 0 or i >= len(symbols) for i in indices):
                raise ValueError("moment_atom_out_of_range:"+image_id)
        elif current is not None:
            indices = sorted(range(len(symbols)), key=lambda i: -abs(current[i]))[:limit]
        else:
            continue
        for i in indices:
            local["atoms"].append(dict(
                atom_1based=i+1, element=symbols[i], history_mu_b=[t[i] if t else None for t in tables],
                delta_mu_b=current[i]-prior[i] if prior and current else None,
                neighbor_delta_mu_b=current[i]-neighbor[i] if neighbor and current else None,
            ))
    return summary


def _band_structures(
    images: dict[str, dict[str, Any]], tags: dict[str, str],
) -> tuple[dict[str, "Structure"], dict[str, Any]]:
    """Check only POSCAR invariants; positions along a reaction path are expected to differ."""
    import numpy as np
    from ase.io import ParseError

    structures = {}
    conflicts = {}
    unreadable = []
    reference_id = None
    fixed_cell = not tags.get("LNEBCELL", "").strip(".").upper().startswith("T")
    for image_id, row in sorted(images.items()):
        if not row.get("poscar"):
            continue  # missing files already have a separate collection issue
        try:
            atoms, mask = _structure(row["poscar"])
        except (ParseError, ValueError, IndexError, ArithmeticError, OSError, KeyError, RuntimeError, StopIteration):
            unreadable.append(image_id)
            continue
        structures[image_id] = (atoms, mask)
        if reference_id is None:
            reference_id = image_id
            continue
        reference, flags = structures[reference_id]
        issues = []
        if not np.array_equal(atoms.numbers, reference.numbers):
            issues.append("species_order")
        if mask != flags:
            issues.append("selective_dynamics")
        if fixed_cell and not np.allclose(atoms.cell.array, reference.cell.array, rtol=0, atol=1e-8):
            issues.append("lattice")
        if issues:
            conflicts[image_id] = issues
    return structures, dict(
        reference_image=reference_id, conflicting_images=conflicts, unreadable_images=unreadable,
        source="POSCAR", fixed_cell_checked=fixed_cell, same_element_mapping_verified=False,
    )


def diagnose_band(snapshot, top_atoms=3, moment_atoms_1based=None):
    tags = incar_values(snapshot["incar"])
    structures, structure_review = _band_structures(snapshot["images"], tags)
    comparable = not structure_review["conflicting_images"]
    rows = []
    collection_issues = {
        key: {field: value[field] for field in ("error", "failed_file", "file_issue", "missing_files") if field in value}
        for key, value in sorted(snapshot["images"].items()) if value.get("error")
    }
    for image_id, image in sorted(snapshot["images"].items())[1:-1]:
        # A failed frame check suppresses its summary in this result only.
        history = [dict(entry) for entry in image.get("history", [])]
        for item in history:
            if evidence := image.get("frame_checks", {}).get(str(item["step"])):
                item["electronic_stop"] = electronic_stop(evidence["markers"])
                item["tangent_reported"] = evidence["tangent_reported"]
                item["table_checked"] = image_id in structures and evidence["rows"] == len(structures[image_id][0])
                if not item["table_checked"]:
                    item.pop("optimizer_max_ev_per_ang", None)
            line = image.get("timings", {}).get(str(item["step"]), "")
            if line and (sample := parse_outcar_loop_seconds(line)) and sample[0] == "LOOP+":
                item["ionic_loop_seconds"] = sample[1]
        row = dict(image_id=image_id, atoms=[], history=history, projection_status="unavailable",
                   outcar_run=image.get("outcar_run", "unverified"),
                   terminal_ionic_accuracy_reported=image.get("terminal_ionic_accuracy_reported"))
        row["electronic_stop"] = electronic_stop(image.get("electronic_markers", []))
        row["newer_cycle_seen"] = image.get("newer_cycle_seen")
        rows.append(row)
        if history:
            row.update(history[-1])
            if len(history) >= 2 and all(h["magnetization_mu_b"] is not None for h in history[-2:]):
                row["magnetization_change_mu_b"] = history[-1]["magnetization_mu_b"]-history[-2]["magnetization_mu_b"]
        if image.get("error") or not image.get("frame"):
            row.pop("optimizer_max_ev_per_ang", None)
            if history:
                history[-1].pop("optimizer_max_ev_per_ang", None)
            row["error"] = image.get("error", "missing_force_frame")
            continue
        try:
            if image_id not in structures:
                raise ValueError("invalid_structure")
            row["projection_status"] = _project(row, image, tags, top_atoms, structures[image_id])
        except (ValueError, IndexError, ArithmeticError, OSError, KeyError) as exc:
            row["error"] = str(exc)[:120]
            row["projection_status"] = "invalid_table_or_structure"
            row.pop("optimizer_max_ev_per_ang", None)
            history[-1].pop("optimizer_max_ev_per_ang", None)
    steps = {r.get("step") for r in rows}
    synchronized = len(steps) == 1 and None not in steps
    complete = comparable and synchronized and all("optimizer_max_ev_per_ang" in r for r in rows)
    peak = max(r["optimizer_max_ev_per_ang"] for r in rows) if complete else None
    # The existing peak_images denotes the optimizer-force maximum, not
    # the highest-energy image. Neither establishes a barrier or a saddle.
    failures = [r["image_id"] for r in rows if r["electronic_stop"] == "failure_reported"]
    unconfirmed = [r["image_id"] for r in rows if r["electronic_stop"] == "unconfirmed"]
    compare_energy = complete and not failures
    energy_peak = max(r["energy_ev"] for r in rows) if compare_energy else None
    energy_zero = min(r["energy_ev"] for r in rows) if compare_energy else None
    relative = {r["image_id"]: r["energy_ev"] - energy_zero for r in rows if compare_energy}
    if any(not math.isfinite(v) for v in relative.values()):
        raise ValueError("nonfinite_neb_relative_energy")
    unresolved = [r["image_id"] for r in rows if r["terminal_ionic_accuracy_reported"] is not True]
    magnets = [r.get("magnetization_mu_b") for r in rows]
    threshold = float(tags.get("EDIFFG", "0").upper().replace("D", "E"))
    threshold = -threshold if math.isfinite(threshold) and threshold < 0 else None
    aligned = _aligned_history(rows) if comparable else []
    peaks = [h for h in aligned if h.get("highest_internal_images")]
    timed = [h for h in aligned if "step_max_seconds" in h]
    matched = complete and len(timed) == len(aligned) and bool(timed)
    counts: dict[str, int] = {}
    for item in timed:
        for name in item["slowest_images"]:
            counts[name] = counts.get(name, 0) + 1
    timing = dict(source="OUTCAR LOOP+ real time", all_logs_closed=all(r["outcar_run"] == "closed" for r in rows),
                  matched_steps=len(timed), last_step=timed[-1]["step"] if timed else None,
                  slowest_counts=counts, mean_step_max_seconds=(
                      sum(h["step_max_seconds"] for h in timed)/len(timed) if matched else None))
    ok = compare_energy and not collection_issues and not structure_review["unreadable_images"]
    return dict(status="ok" if ok else "partial", structure_review=structure_review,
                image_review={
                    "electronic_failure_images": failures,
                    "electronic_unconfirmed_images": unconfirmed,
                    "newer_cycle_images": [r["image_id"] for r in rows if r["newer_cycle_seen"]],
                    "closed_without_ionic_stop": [
                        r["image_id"] for r in rows if r["terminal_ionic_accuracy_reported"] is False
                    ],
                    "at_or_above_force_target": [
                        r["image_id"] for r in rows
                        if "optimizer_max_ev_per_ang" in r and r["optimizer_max_ev_per_ang"] >= threshold
                    ] if threshold is not None else None,
                },
                collection_issues_by_image=collection_issues,
                images=rows, band_history=aligned, timing=timing,
                last_common_sample=peaks[-1] if peaks else None,
                last_common_sample_with_tangent=next(
                    (h for h in reversed(peaks) if not h["missing_tangent_projection"]), None
                ),
                unverified_atom_projections={r["image_id"]: r["projection_status"] for r in rows
                                             if r["projection_status"] != "verified_against_optimizer_max"},
                local_moments=_site_moments(rows, snapshot["images"], tags, moment_atoms_1based, top_atoms,
                                            structures, comparable),
                common_step=rows[0]["step"] if synchronized else None,
                magnetization_range_mu_b=[min(magnets), max(magnets)] if comparable and synchronized and None not in magnets else None,
                max_optimizer_force_ev_per_ang=peak, threshold_ev_per_ang=threshold,
                force_ratio=peak/threshold if peak is not None and threshold else None,
                peak_images_metric="optimizer_max_ev_per_ang",
                internal_energy_profile={
                    "source": "OSZICAR_F_checked_against_OUTCAR_TOTEN",
                    "ionic_step": rows[0]["step"] if complete else None,
                    "highest_internal_images": [r["image_id"] for r in rows if compare_energy and r["energy_ev"] == energy_peak],
                    "max_energy_ev": energy_peak,
                    "relative_energy_ev_by_image": relative,
                    "zero_reference": "minimum_internal_OSZICAR_F",
                    "zero_energy_ev": energy_zero,
                    "electronic_markers_complete": complete and not failures and not unconfirmed,
                    "transition_state_verified": False,
                    "barrier_verified": False,
                },
                ionic_stop_review={
                    "all_terminal_accuracy_markers_aligned": complete and not unresolved,
                    "images_without_confirmed_marker": unresolved,
                    "optimizer_below_force_threshold": peak < threshold if peak is not None and threshold else None,
                    "convergence_verified": False,
                },
                peak_images=[r["image_id"] for r in rows if complete and r["optimizer_max_ev_per_ang"] == peak],
                scientific_qualification_passed=False, can_promote_to_success=False)
