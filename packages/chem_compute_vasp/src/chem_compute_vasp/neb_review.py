"""Descriptive checks on a collected band. Preserve the separate saddle qualification gate."""
from __future__ import annotations

import hashlib
import math
import re
from collections import deque
from decimal import Decimal, InvalidOperation
from io import StringIO
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from chem_compute_vasp.neb_band_reader import _ITER, frame_energy, optimizer_summary
from chem_compute_vasp.neb_progress import _perpendicular
from chem_compute_vasp.walltime_monitor import parse_outcar_loop_seconds


class BandTrace:
    """Consume the same stream as ForceMetrics without a second OUTCAR scan."""

    def __init__(self):
        self._step = None
        self._run_resets = 0
        self._reset()

    def _reset(self):
        if self._step is not None:
            self._run_resets += 1
        self.history = deque(maxlen=10)
        self._pairs = 0
        self._step = self._scf = None
        self.climbing = None
        self.elapsed = 0.0
        self.samples = 0
        self._begin_frame()

    def _begin_frame(self):
        self._energy_lines = []
        self._table = False
        self._invalid = False
        self._neb_line = ""
        self._projection = self._optimizer = None
        self._has_projection = self._has_summary = False

    def _pair(self):
        if self._invalid or not self._has_summary or (self._step and not self._table):
            return [None, None]
        return [self._projection, self._optimizer]

    def _complete_frame(self, table_complete):
        pair = self._pair()
        if None not in pair:
            self.history.append((self._step, pair, self.ionic_energies() if table_complete else {}))
            self._pairs += 1
        self._begin_frame()

    def consume(self, line, *, table_complete=False):
        if line.lstrip().startswith("vasp."):
            self._reset()
        elif "Iteration" in line and (iteration := _ITER.search(line)):
            step, scf = int(iteration[1]), int(iteration[2])
            if self._step is not None and (
                step < self._step or (step == self._step and (scf == 1 or scf < self._scf))
            ):
                self._reset()
            if step != self._step:
                self._complete_frame(table_complete)
            elif self._table:
                self._invalid = True
            self._step, self._scf = step, scf
        elif "TOTAL-FORCE" in line:
            if self._step is None:
                self._complete_frame(table_complete)
            elif self._table:
                self._invalid = True
            else:
                self._begin_frame()
            self._table = True
        elif self._table and ("TOTEN" in line or "energy(sigma->0)" in line):
            # Retain only the ionic footer. A repeated record is ambiguous;
            # never select the last of two or fall back to an SCF energy.
            if len(self._energy_lines) < 3:
                self._energy_lines.append(line)
        elif "NEB:" in line:
            if match := re.search(r"NEB:\s+LCLIMB\s+([TF])\b", line):
                self.climbing = match[1] == "T"
            self._neb_line = line
            if re.match(r"\s*NEB:\s*forces:", line):
                self._invalid |= self._has_projection or self._has_summary
                self._projection = _perpendicular(line)
                self._has_projection = True
        elif "FORCES:" in line and re.match(r"\s*FORCES:\s*max atom\b", line):
            self._invalid |= self._has_summary
            self._has_summary = True
            if summary := optimizer_summary(self._neb_line + line):
                self._optimizer = summary[1]
        if "LOOP:" in line and (sample := parse_outcar_loop_seconds(line)):
            self.elapsed += sample[1]
            self.samples += 1

    def current_table(self):
        return self._table and not self._invalid

    def ionic_energies(self):
        if (not self.current_table() or not self._step or not self._energy_lines
                or len(self._energy_lines) > 2 or not self._energy_lines[-1].endswith("\n")):
            return {}
        total, _, sigma = frame_energy("".join(self._energy_lines))
        return {k: v for k, v in (("TOTEN", total), ("sigma0", sigma)) if v is not None}

    def summary(self, *, table_complete=False):
        latest = self._pair()
        complete = None not in latest
        energies = self.ionic_energies() if table_complete else {}
        history = (list(self.history) + ([(self._step, latest, energies)] if complete else []))[-10:]
        return dict(lclimb_reported=self.climbing, force_samples=self._pairs + int(complete),
                    latest_ionic_step=self._step, observed_run_resets=self._run_resets,
                    latest_perpendicular_and_optimizer_ev_per_ang=latest,
                    recent_force_ionic_steps=[step for step, _, _ in history],
                    recent_perpendicular_and_optimizer_ev_per_ang=[pair for _, pair, _ in history],
                    recent_force_energies_ev=[energy for _, _, energy in history],
                    mean_loop_seconds=self.elapsed / self.samples if self.samples else None)


_POSITION_TOLERANCE = 9e-6  # Half a unit in each printed five-place Cartesian component.


class ContcarForceFrame(BaseModel):
    """Readback of the geometry evaluated in the image OUTCAR, not a saddle test."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Literal["matching_positions", "different_positions"]
    atom_1based: int = Field(ge=1)
    maximum_position_difference_angstrom: float = Field(ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def check_difference(self) -> Self:
        if (self.maximum_position_difference_angstrom > _POSITION_TOLERANCE) != (self.status == "different_positions"):
            raise ValueError("inconsistent_contcar_force_frame")
        return self


def compare_force_positions(atoms: Any, positions: list[tuple[float, ...]]) -> ContcarForceFrame:
    import numpy as np

    from chem_compute_vasp.endpoint_identity import image_distances

    distances = image_distances(np.asarray(positions) - atoms.positions, atoms.cell)
    index = int(np.argmax(distances))
    distance = float(distances[index])
    return ContcarForceFrame(
        status="different_positions" if distance > _POSITION_TOLERANCE else "matching_positions",
        atom_1based=index+1, maximum_position_difference_angstrom=distance,
    )


def _endpoint_row_review(atoms: Any, positions: list[tuple[float, ...]]) -> dict:
    """Screen nearest periodic sites, without reordering the path or inferring atom identity."""
    import numpy as np
    from ase import Atoms

    from chem_compute_vasp.endpoint_identity import _distance_rows

    n = len(atoms)
    combined = Atoms(positions=np.vstack((positions, atoms.positions)), cell=atoms.cell, pbc=True)
    distances = _distance_rows(combined, list(range(n)), list(range(n, 2*n)), pbc=[True]*3)
    result = dict(
        basis="OUTCAR_positions_to_POSCAR_sites_MIC_in_POSCAR_cell", mapping_verified=False,
        ordered_tolerance_angstrom=_POSITION_TOLERANCE,
        next_check="Recover the original endpoint inputs and final geometry. Check cell, species, constraints "
                   "and atom indices across the path. Do not reorder one endpoint to force agreement.",
    )
    used = set()
    changed = []
    maximum = 0.0
    for i, row in enumerate(distances):
        j = int(np.argmin(row))
        nearest = float(row[j])
        # Either distance could shift by the force-table print uncertainty.
        if not math.isfinite(nearest) or np.count_nonzero(row <= nearest + 2*_POSITION_TOLERANCE) != 1:
            return dict(result, status="ambiguous_nearest_sites")
        if j in used:
            return dict(result, status="non_bijective_nearest_sites")
        if atoms.numbers[i] != atoms.numbers[j]:
            return dict(result, status="crosses_poscar_species")
        used.add(j)
        maximum = max(maximum, nearest)
        if i != j:
            changed.append({"outcar_row_1based": i+1, "nearest_poscar_row_1based": j+1})
    return dict(result, status="nearest_sites_reordered" if changed else "same_order_still_displaced",
                changed_row_count=len(changed), first_changed_rows=changed[:12],
                maximum_nearest_distance_angstrom=maximum,
                residual_exceeds_ordered_tolerance=maximum > _POSITION_TOLERANCE)


def endpoint_geometry_review(
    atoms: Any, positions: list[tuple[float, ...]], header: str, cycle: str,
    comparison: ContcarForceFrame,
) -> dict:
    """Separate the archived endpoint from the input and evaluated OUTCAR frames."""
    import numpy as np

    from chem_compute_vasp.force_metrics import ForceMetrics
    from chem_compute_vasp.text_output import RelaxationStep

    initial, final = RelaxationStep(), RelaxationStep()
    forces = ForceMetrics()
    for line in header.splitlines():
        if _ITER.search(line) or "TOTAL-FORCE" in line:
            break
        initial.consume_line(line, forces)
    for line in cycle.partition("TOTAL-FORCE")[0].splitlines():
        final.consume_line(line, forces)

    def compare(cell, xyz, frame=None):
        if cell is None:
            return {"cell": "unavailable"}
        if not np.allclose(cell, atoms.cell, rtol=0, atol=_POSITION_TOLERANCE):
            return {"cell": "different"}
        if xyz is None or len(xyz) != len(atoms):
            return {"cell": "matching", "status": "positions_unavailable"}
        frame = frame or compare_force_positions(atoms, xyz)
        direct = np.linalg.norm(np.asarray(xyz) - atoms.positions, axis=1)
        return dict(
            frame.model_dump(), cell="matching", maximum_unwrapped_difference_angstrom=float(direct.max()),
            matches_only_after_periodic_wrap=bool(
                frame.status == "matching_positions" and direct.max() > _POSITION_TOLERANCE
            ),
        )

    start = initial.input_positions
    xyz = np.asarray(start) @ initial.input_cell if start and initial.input_cell else None
    first = compare(initial.input_cell, xyz)
    last = compare(final.cell, positions, comparison)
    review = dict(
        reference="POSCAR", basis="ordered_rows_periodic_MIC", tolerance_angstrom=_POSITION_TOLERANCE,
        outcar_input=first, outcar_final_force=last, mapping_verified=False,
    )
    if last.get("status") == "different_positions":
        # Keep the optional quadratic nearest-site screen bounded even for very large paths.
        review["row_review"] = (_endpoint_row_review(atoms, positions) if len(atoms)**2 <= 1_000_000
                                else {"status": "pair_budget_exceeded", "mapping_verified": False})
    if last.get("status") != "matching_positions":
        review["next_check"] = (
            "Compare path POSCAR with original endpoint POSCAR, relaxed CONTCAR and OUTCAR final force table. "
            "Check lattice, species, constraints and row identities against the adjacent image before rerunning. "
            "Nearest sites cannot authorize renumbering."
        )
    return review


def endpoint_frame(directory: Path, positions: list[tuple[float, ...]]) -> dict:
    """Compare each fixed endpoint independently, even if an interior CONTCAR is missing."""
    source = directory / "POSCAR"
    result = {"source": str(source), "status": "unavailable"}
    try:
        from chem_compute_vasp.calculation_analysis import _read_endpoint

        if source.is_file() and not source.is_symlink():
            atoms = _read_endpoint(source.read_text(encoding="utf-8"))
            if atoms is not None:
                if len(atoms) != len(positions):
                    return dict(result, status="atom_count_mismatch")
                result.update(compare_force_positions(atoms, positions).model_dump())
                if result["status"] == "different_positions":
                    result["row_review"] = _endpoint_row_review(atoms, positions)
    except (ImportError, OSError, ValueError, RuntimeError, ArithmeticError, IndexError):
        pass
    return result


def _energy_review(images, profile):
    """Compare one convention across the entire path, allowing a common energy zero."""
    if not images or profile["parser_blockers"]:
        return {}
    points = profile["neb_dat"]["points"]
    # Half a printed place on each side (native OUTCAR prints eight
    # decimals). This is a rounding check, not a convergence tolerance.
    radii = []
    for point in points:
        token = point["raw"].partition("#")[0].split()[2 if "image_index" in point else 1]
        try:
            exponent = Decimal(token.upper().replace("D", "E")).as_tuple().exponent
        except InvalidOperation:
            return {}
        if not isinstance(exponent, int):
            return {}
        radii.append(0.5 * 10.0 ** min(308, exponent) + 5.1e-9)
    result = {}
    for kind in ("TOTEN", "sigma0"):
        if not all(kind in row["outcar_energies_ev"] for row in images):
            continue
        offsets = [p["energy"] - row["outcar_energies_ev"][kind]
                   for p, row in zip(points, images, strict=True)]
        spread = max(offsets) - min(offsets)
        if not math.isfinite(spread):
            continue
        lower = max(x - r for x, r in zip(offsets, radii, strict=True))
        upper = min(x + r for x, r in zip(offsets, radii, strict=True))
        result[kind] = {"common_offset_within_print_precision": lower <= upper,
                        "offset_spread_ev": spread}
    return result


def _internal_peak_history(internal):
    """Only intersect numbered force pairs with complete tables and ionic energy footers."""
    if not internal:
        return []
    frames = {
        row["image"]: {step: energy for step, energy in zip(
            row["recent_force_ionic_steps"], row["recent_force_energies_ev"], strict=True,
        ) if step and energy}
        for row in internal
    }
    history = []
    for step in sorted(set.intersection(*(set(frame) for frame in frames.values()))):
        peaks = {}
        for kind in ("TOTEN", "sigma0"):
            if all(kind in frame[step] for frame in frames.values()):
                maximum = max(frame[step][kind] for frame in frames.values())
                peaks[kind] = [name for name, frame in frames.items() if frame[step][kind] == maximum]
        if peaks:
            history.append({"step": step, "highest_internal_images": peaks,
                            "current_for_all": all(step == r["latest_ionic_step"] for r in internal)})
    return history


def sampled_output_review(images, profile, geometry):
    """Keep sampled energies readable; a force frame alone cannot date neb.dat."""
    internal = images[1:-1]
    steps = {r["image"]: r["latest_ionic_step"] for r in internal if r["latest_ionic_step"]}
    highest = max(steps.values(), default=0)
    behind = [i for i, step in steps.items() if step < highest]
    missing = [r["image"] for r in internal if None in r["latest_perpendicular_and_optimizer_ev_per_ang"]]
    conflicts = []
    reset_mismatch = len({r["observed_run_resets"] for r in internal}) > 1
    if reset_mismatch:
        conflicts.append("internal_run_reset_mismatch")
    if behind:
        conflicts.append("internal_ionic_step_mismatch")
    incomplete = [r["image"] for r in internal if r["latest_ionic_step"] and (
        r["max_force"] is None or r["latest_perpendicular_and_optimizer_ev_per_ang"][1] is None
    )]
    if incomplete:
        conflicts.append("current_force_frame_incomplete")
    mismatches = [r["image"] for r in images if r.get("endpoint_force_frame", {}).get("status")
                  in ("different_positions", "atom_count_mismatch")]
    if mismatches:
        conflicts.append("endpoint_force_frame_mismatch")
    if geometry.get("candidate_review", {}).get("blockers"):
        conflicts.append("candidate_geometry_conflict")
    # A single lagging image changes the offset spread without saying
    # anything about the sampled profile at either ionic step.
    energies = _energy_review(images, profile) if not (behind or reset_mismatch) else {}
    history = _internal_peak_history(internal) if not (profile["parser_blockers"] or reset_mismatch) else []
    if energies and not any(v["common_offset_within_print_precision"] for v in energies.values()):
        conflicts.append("sampled_energy_offsets_disagree")
    return {
        "status": "needs_review" if conflicts else "unverified",
        "source_binding_verified": False, "saddle_verified": False,
        "internal_peak_history": history,
        "conflicts": conflicts, "internal_ionic_steps": steps, "behind_highest_step": behind,
        "unknown_internal_steps": [r["image"] for r in internal if not r["latest_ionic_step"]],
        "missing_current_force_pair": missing, "incomplete_current_frames": incomplete,
        "endpoint_position_conflicts": mismatches, "energy_comparison": energies,
        "unchecked_endpoints": [
            r["image"] for r in (images[:1] + images[-1:] if len(images) >= 3 else [])
            if r.get("endpoint_force_frame", {}).get("status", "unavailable") == "unavailable"
        ],
        "next_check": "Match endpoint POSCARs and internal CONTCARs to the force tables, collect the same "
                      "ionic step for all internal images and regenerate neb.dat with one energy convention. "
                      "Agreement alone cannot verify provenance or a saddle.",
    }


def _candidate_review(
    source: Path, raw: bytes, atoms: Any, positions: list[tuple[float, ...]] | None,
) -> dict[str, object]:
    """Compare available frames, never assume that neb.dat describes the current CONTCAR."""
    import numpy as np

    from chem_compute_vasp.calculation_analysis import _read_endpoint
    from chem_compute_vasp.force_metrics import poscar_mask_text

    blockers: list[str] = []
    review: dict[str, object] = dict(
        image=source.parent.name, source=str(source), sha256=hashlib.sha256(raw).hexdigest(),
        blockers=blockers, energy_binding_verified=False, saddle_verified=False,
        force_frame="unavailable", input_constraints="unavailable",
    )
    if positions is not None:
        review["force_source"] = str(source.with_name("OUTCAR"))
        observed = np.asarray(positions)
        if observed.shape != atoms.positions.shape:
            review.update(force_atom_count=len(observed), structure_atom_count=len(atoms))
            review["force_frame"] = "atom_count_mismatch"
            blockers.append("candidate_force_frame_atom_count_mismatch")
        else:
            frame = compare_force_positions(atoms, positions)
            review.update(
                force_frame=frame.status, atom_1based=frame.atom_1based,
                maximum_position_difference_angstrom=frame.maximum_position_difference_angstrom,
            )
            if frame.status == "different_positions":
                blockers.append("candidate_force_frame_mismatch")

    initial = source.with_name("POSCAR")
    if initial.is_symlink() or initial.exists():
        review["constraint_source"] = str(initial)
        try:
            if initial.is_symlink() or not initial.is_file():
                raise ValueError("invalid_candidate_source")
            text = initial.read_text(encoding="utf-8")
            start = _read_endpoint(text)
            if start is None or not np.isfinite(start.positions).all():
                raise ValueError("invalid_candidate_structure")
            mask = poscar_mask_text(text, project_lattice=True)
            final_mask = poscar_mask_text(raw.decode("utf-8"), project_lattice=True)
            if (start.get_chemical_symbols() != atoms.get_chemical_symbols()
                    or not np.allclose(start.cell, atoms.cell, atol=1e-6, rtol=0)):
                review["input_constraints"] = "incompatible_structure"
                blockers.append("candidate_input_structure_mismatch")
            elif mask != final_mask:
                review["input_constraints"] = "changed_flags"
                blockers.append("candidate_constraint_mismatch")
            else:
                # Selective dynamics flags apply to direct axes even for Cartesian input.
                delta = atoms.get_scaled_positions(wrap=False) - start.get_scaled_positions(wrap=False)
                drift = np.abs(delta - np.rint(delta)) * atoms.cell.lengths()
                moved = np.any((drift > 9e-6) & ~np.asarray(mask), axis=1)
                if np.any(moved):
                    review["input_constraints"] = "frozen_coordinates_moved"
                    review["moved_atoms_1based"] = (np.flatnonzero(moved) + 1).tolist()
                    blockers.append("candidate_fixed_coordinate_moved")
                else:
                    review["input_constraints"] = "consistent"
        except (OSError, ValueError, IndexError, RuntimeError, StopIteration, KeyError, ArithmeticError, TypeError):
            review["input_constraints"] = "unreadable"
            blockers.append("candidate_input_unreadable")
    return review


def geometry_review(
    dirs: list[Path], peak: int | None, *, peak_positions: list[tuple[float, ...]] | None = None,
):
    """Use exact ordered images and minimum-image steps. Never infer a saddle from a peak."""
    if len(dirs) < 3:
        return {"status": "missing_images"}
    paths = [p / ("POSCAR" if i in (0, len(dirs)-1) else "CONTCAR") for i, p in enumerate(dirs)]
    result: dict[str, object] = {"status": "incomplete", "missing_images": [
        p.parent.name for p in paths if p.parent.is_symlink() or p.is_symlink() or not p.is_file()
    ]}
    if result["missing_images"]:
        return result
    try:
        import numpy as np
        from ase.data import covalent_radii
        from ase.geometry import find_mic
        from ase.io import read
        from ase.neighborlist import neighbor_list

        raw = paths[peak].read_bytes() if peak is not None and 0 < peak < len(paths)-1 else None
        structures = [
            read(StringIO(raw.decode("utf-8")) if raw is not None and i == peak else p, format="vasp")
            for i, p in enumerate(paths)
        ]
        first = structures[0]
        if any(a.get_chemical_symbols() != first.get_chemical_symbols()
               or not np.allclose(a.cell, first.cell, atol=1e-6, rtol=0)
               or not np.isfinite(a.positions).all() or a.get_volume() < 1e-6 for a in structures):
            return {"status": "incompatible_images"}
        contacts = []
        for i, atoms in enumerate(structures):
            # Screen only severe overlaps. The ratio is a warning, never a bond assignment.
            a, b, d = neighbor_list("ijd", atoms, 0.6 * covalent_radii[atoms.numbers])
            if len(d):
                j = int(np.argmin(d))
                contacts.append(dict(index=i, atoms_zero_based=[int(a[j]), int(b[j])], distance_ang=float(d[j])))
        steps = [find_mic(b.positions-a.positions, first.cell)[0].ravel() for a, b in pairwise(structures)]
        gaps = [float(np.linalg.norm(delta)) for delta in steps]
        result.update(status="screened", close_contacts=contacts, adjacent_displacements_ang=gaps,
                      repeated_after=[i for i, gap in enumerate(gaps) if gap < 1e-8],
                      backward_turn_indices=[i for i, (a, b) in enumerate(pairwise(steps), 1) if a @ b < 0])
        if peak is not None and raw is not None:
            review = _candidate_review(paths[peak], raw, structures[peak], peak_positions)
            result["candidate_review"] = review
            if not review["blockers"]:
                result["ts_candidate"] = dict(
                    image=review["image"], source=review["source"], sha256=review["sha256"],
                    next_gate="vasp_neb_qualify_barrier", energy_binding_verified=False, saddle_verified=False,
                )
    except ImportError:
        return {"status": "modeling_dependencies_unavailable"}
    except (OSError, ValueError, IndexError, RuntimeError, StopIteration, KeyError, ArithmeticError, TypeError):
        return {"status": "invalid_geometry"}
    return result
