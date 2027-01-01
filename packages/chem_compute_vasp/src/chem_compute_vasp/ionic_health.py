"""Observations aligned to terminated OUTCAR force blocks, in file order."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from itertools import pairwise
from statistics import mean

from chem_compute_vasp.diagnostic_trends import _force_trend, contiguous_force_window
from chem_compute_vasp.execution_settings import OutcarSettings, within_print_resolution
from chem_compute_vasp.force_metrics import ForceMetrics
from chem_compute_vasp.periodic_sampling import OutcarGrid, native_spacing_prediction
from chem_compute_vasp.relaxation_progress import prefix_assessment, segment_progress
from chem_compute_vasp.text_output import (
    _OUTCAR_MAGNETIZATION_RECORD,
    ElectronicCycleTracker,
    outcar_cell_moment,
)

_WARNING = re.compile(r"\b(WARNING|BRMIX|ZBRENT|EDDDAV|ZHEGV|VERY BAD NEWS)\b", re.I)
_RMS = re.compile(r"rms\(total\)\s*=\s*(\S+)")
_RANKS = re.compile(r"running\s+(\d+)\s+mpi-ranks")
_BAND = re.compile(r"distr:\s+one band on NCORE=\s*(\d+)")
_NBANDS = re.compile(r"number of bands\s+NBANDS\s*=\s*(\d+)")


def _number(value: str | None) -> float | None:
    try:
        n = float(str(value).upper().replace("D", "E"))
    except (TypeError, ValueError):
        return None
    return n if math.isfinite(n) else None


def _adjacent(previous, current):
    a, b = previous["ionic_iteration"], current["ionic_iteration"]
    return a is not None and b == a + 1


def _scf_history(frames):
    """Only complete, numbered force frames can establish consecutive evidence."""
    failed = longest = successes = 0
    previous = None
    recovered = False
    for frame in frames:
        if not previous or not _adjacent(previous, frame):
            failed = successes = 0
            recovered = False
        status = frame["scf_converged"]
        if status is True:
            recovered = recovered or bool(failed)
            successes += 1
            failed = 0
        else:
            failed = failed + 1 if status is False else 0
            longest = max(longest, failed)
            successes = 0
            recovered = False
        previous = frame
    suffix = contiguous_force_window(frames)
    windows = {}
    for n in (5, 10, 20):
        sample = [f["scf_converged"] for f in suffix[-n:]]
        windows[str(n)] = {
            "observed": len(sample), "unknown": sample.count(None), "failed": sample.count(False),
            "converged_fraction": sample.count(True) / len(sample) if sample and None not in sample else None,
        }
    return {
        "scope": "complete_force_frames", "windows": windows,
        "longest_failed_streak": longest, "trailing_failed_streak": failed,
        "trailing_converged_streak": successes,
        "latest_status": "failed" if failed else "recovered" if recovered else "converged" if successes else "unknown",
    }


def _bond_history(frames, rules):
    for index, rule in enumerate(rules):
        first = peak = previous = None
        streak = longest = outside = unknown = recoveries = 0
        for frame in frames:
            if previous is None or not _adjacent(previous, frame):
                streak = 0
            previous = frame
            distances = frame.get("bond_distances_ang")
            if distances is None:
                unknown += 1
                streak = 0
                continue
            distance = distances[index]
            peak = distance if peak is None else max(peak, distance)
            if not rule["min_ang"] <= distance <= rule["max_ang"]:
                if not outside:
                    first = frame["ionic_iteration"]
                outside += 1
                streak += 1
                longest = max(longest, streak)
            else:
                recoveries += int(streak > 0)
                streak = 0
        yield {
            **rule, "first_outside_iteration": first, "outside_frames": outside,
            "max_distance_ang": peak, "longest_outside_streak": longest,
            "unknown_frames": unknown, "returns_inside": recoveries,
            "last_outside": bool(streak) if frames[-1].get("bond_distances_ang") else None,
        }


def _segment(frames, parameters, bonds):
    count = len(frames)
    field = (
        "active_max_force_ev_per_ang"
        if any(frame["active_max_force_ev_per_ang"] is not None for frame in frames)
        else "max_force_ev_per_ang"
    )
    forces = [frame[field] for frame in frames]
    gaps = sum(not _adjacent(a, b) for a, b in pairwise(frames))
    differences = [b - a for a, b in pairwise(forces)] if None not in forces and not gaps else []
    turns = sum(a * b < 0 for a, b in pairwise(differences))
    latest = _force_trend(frames[-5:], field)
    alternating = latest and latest["alternating_last_five"]
    stall = 0
    for change in reversed(differences):
        if change != 0:
            break
        stall += 1
    iterations = [f["scf_iterations"] for f in frames]
    known = [n for n in iterations if n is not None]
    failed = sum(f["scf_converged"] is False for f in frames)
    unknown = sum(f["scf_converged"] is None for f in frames)
    limit = _number(parameters.get("NELM"))
    threshold = _number(parameters.get("EDIFFG"))
    met: dict[str, int | None] = {}
    below: dict[str, int | None] = {}
    scf_below: dict[str, int | None] = {}
    if threshold is not None and threshold < 0:
        for key in (
            "active_max_force_ev_per_ang",
            "adsorbate_active_max_ev_per_ang",
            "substrate_active_max_ev_per_ang",
        ):
            met[key] = None
            observed = passed = confirmed = 0
            for row in frames:
                if row.get(key) is None:
                    continue
                observed += 1
                if row[key] < -threshold:
                    if met[key] is None:
                        met[key] = row["step"]
                    passed += 1
                    confirmed += int(row["scf_converged"] is True)
            below[key] = passed if observed else None
            scf_below[key] = confirmed if observed else None
    for first, second in pairwise(frames):
        if not _adjacent(first, second):
            continue
        if second["free_energy_ev"] is not None and first["free_energy_ev"] is not None:
            second["energy_change_ev"] = second["free_energy_ev"] - first["free_energy_ev"]
        before = first.get("adsorbate_site_moments_mu_b") or {}
        after = second.get("adsorbate_site_moments_mu_b") or {}
        flips = [int(i) for i, m in after.items() if i in before and m * before[i] < 0]
        if flips:
            second["projected_x_sign_changes_1based"] = flips
    return {
        "parameters": parameters,
        "frames": frames,
        "progress": segment_progress(frames),
        "scf_history": _scf_history(frames),
        "discontinuities": gaps,
        **({"bond_history": list(_bond_history(frames, bonds))} if bonds else {}),
        "projected_x_sign_change_frames": sum("projected_x_sign_changes_1based" in f for f in frames),
        "sign_changes_with_scf_failure": sum(
            "projected_x_sign_changes_1based" in f and f["scf_converged"] is False for f in frames
        ),
        "max_force_atom_counts_1based": dict(Counter(
            str(f["active_max_force_atom_1based"]) for f in frames if f.get("active_max_force_atom_1based")
        )),
        "first_scf_iterations": iterations[0],
        "total_scf_iterations": sum(known) if len(known) == count else None,
        "mean_scf_iterations": mean(known) if len(known) == count else None,
        "nelm_contact_fraction": sum(n >= limit for n in known) / count
        if limit and len(known) == count
        else None,
        "nelm_contact_steps": sum(n >= limit for n in known) if limit and len(known) == count else None,
        "nonconverged_fraction": failed / count if not unknown else None,
        "nonconverged_steps": failed,
        "unknown_scf_steps": unknown,
        "first_step_below_negative_ediffg": met,
        "steps_below_negative_ediffg": below,
        "scf_converged_steps_below_negative_ediffg": scf_below,
        "first_windows": {
            str(n): _force_trend(frames[:n], field)
            if len(contiguous_force_window(frames[:n])) == n else None
            for n in (5, 10, 20)
        },
        "turning_fraction": turns / (count - 2) if count > 2 and differences else None,
        "trailing_exact_plateau_steps": stall if differences else None,
        "repeated_printed_geometries": sum(
            f["repeated_geometry"] for f in frames if f["repeated_geometry"] is not None
        )
        if all(f["repeated_geometry"] is not None for f in frames)
        else None,
        "review": "check_scf_optimizer_geometry_and_spin"
        if failed or alternating
        else "inspect_trend",
        "review_basis": "explicit SCF failure or alternating last five continuous forces, advisory only (v2)",
    }


def _substrate_motion(displacements, ads, normal, mask, start):
    """Separate the least-squares translation of non-adsorbates from internal motion."""
    import numpy as np

    selected = np.array([i in ads for i in range(1, len(displacements) + 1)])
    support = displacements[~selected]
    drift = support.mean(axis=0)
    residual = np.linalg.norm(support - drift, axis=1)
    relative = displacements[selected].mean(axis=0) - drift
    report = dict(
        from_step=start,
        translation_ang=drift.tolist(),
        residual_rms_ang=float(np.sqrt(np.mean(residual**2))),
        residual_max_ang=float(residual.max()),
        adsorbate_relative_translation_ang=relative.tolist(),
    )
    if normal:
        report["adsorbate_relative_normal_ang"] = float(relative @ normal)
    if mask:
        fixed = ~np.any(mask, axis=1) & ~selected
        if np.any(fixed):
            report["fixed_max_displacement_ang"] = float(np.linalg.norm(displacements[fixed], axis=1).max())
    return report


def _nearest_interface(xyz, cell, ads, forces):
    """Report the observed 3D minimum, not a surface bond or a unique site assignment."""
    import numpy as np
    from ase.geometry import find_mic

    others = np.array([i for i in range(len(xyz)) if i + 1 not in ads])
    # Reduce each adsorbate separately rather than forming an all-pairs distance matrix.
    nearest = math.inf
    pairs = []
    count = 0
    for i in sorted(ads):
        _, distances = find_mic(xyz[i - 1] - xyz[others], cell)
        minimum = float(distances.min())
        if np.round(minimum, 9) < np.round(nearest, 9):
            pairs.clear()
            count = 0
        nearest = min(minimum, nearest)
        tied = others[np.round(distances, 9) == np.round(nearest, 9)]
        count += len(tied)
        for j in tied[:8 - len(pairs)]:
            pairs.append(dict(
                adsorbate_1based=i, other_1based=int(j) + 1,
                adsorbate_raw_force_ev_per_ang=forces[i - 1],
            ))
    return dict(
        distance_ang=nearest, minimum_image="3d", pair_count=count, pairs=pairs,
        scope="All unselected atoms, including possible solvent or coadsorbates. Not a bond or site assignment.",
    )


class IonicHealth:
    def __init__(self, options):
        self.bonds = options.get("bonds", [])
        if not isinstance(self.bonds, list) or len(self.bonds) > 128:
            raise ValueError("trajectory_bonds_invalid")
        for rule in self.bonds:
            if (not isinstance(rule, dict)
                    or any(type(rule.get(k)) is not int or rule[k] < 1 for k in ("i_1based", "j_1based"))
                    or rule["i_1based"] == rule["j_1based"]
                    or any(type(rule.get(k)) not in (float, int) or not math.isfinite(rule[k])
                           for k in ("min_ang", "max_ang"))
                    or not 0 <= rule["min_ang"] <= rule["max_ang"]):
                raise ValueError("trajectory_bond_rule_invalid")
        self.ads = set(options.get("adsorbate_indices_1based") or [])
        if any(type(i) is not int or i < 1 for i in self.ads):
            raise ValueError("adsorbate_indices_must_be_one_based")
        self.requested_ads = self.ads
        self.normal = options.get("surface_normal")
        if self.normal is not None:
            length = math.hypot(*self.normal)
            if len(self.normal) != 3 or not math.isfinite(length) or length == 0:
                raise ValueError("finite_nonzero_surface_normal_required")
            self.normal = [x / length for x in self.normal]
        self.params = {}
        self.header_settings = OutcarSettings()
        self.execution = {}
        self.segments = []
        self.frames = []
        self.warnings = Counter()
        self.grid = OutcarGrid()
        self.ionic = None
        self.previous = None
        self.previous_cell = None
        self.previous_move = None
        self.displacements = None
        self.previous_keys: tuple[bytes, ...] = ()
        self.seen = set()
        self.last_step = 0
        self.last_converged_geometry = None
        self.capture_geometry = options.get("capture_restart_frame") is True
        self.capture_reference = options.get("include_force_reference") is True
        self.capture_identity = options.get("_locate_force_frames") is True
        self.elements = []
        self.counts = []
        self.force_headers = 0
        self.reference = None
        self.bound = None
        self._reset()

    def _reset(self):
        self.iterations = None
        self.energies = []
        self.bound = None
        self._reset_electronic_observations()

    def _reset_electronic_observations(self) -> None:
        self.converged: bool | None = None
        self.mag: float | None = None
        self.rms: float | None = None
        self.moments: list[float | None] | None = None
        self.reading_moments = False
        self.vector_moments = False

    def _reset_motion(self) -> None:
        self.previous = self.previous_cell = self.previous_move = self.displacements = None
        self.previous_keys = ()
        self.seen.clear()

    def _finish(self):
        if self.frames:
            self.segments.append(_segment(self.frames, self.params.copy(), self.bonds))
        self.frames = []
        self._reset_motion()
        self.last_converged_geometry = None
        self.ionic = None
        self._reset()

    def consume(self, line: str, forces: ForceMetrics, cell, iteration, energy, sample):
        if line.lstrip().lower().startswith("vasp."):
            self._finish()
            self.params.clear()
            self.header_settings = OutcarSettings()
            self.last_converged_geometry = None
        header = self.header_settings
        if not self.frames and ("INCAR:" in line or header.in_echo):
            header.consume(line or "\n")  # A blank line ends the echoed INCAR.
        if (self.capture_reference or self.capture_identity) and not self.last_step:
            if "VRHFIN" in line and (symbol := re.search(r"VRHFIN\s*=\s*([A-Z][a-z]?)\s*:", line)):
                self.elements.append(symbol[1])
            if "ions per type" in line:
                counts = line.partition("=")[2].split()
                self.counts = [int(x) for x in counts if x.isdecimal()]
            if "TOTAL-FORCE" in line.upper():
                self.force_headers += 1
        if match := _RANKS.search(line):
            self.execution["mpi_ranks"] = int(match[1])
        if match := _BAND.search(line):
            self.execution["NCORE"] = int(match[1])
        if match := _NBANDS.search(line):
            self.execution["NBANDS"] = int(match[1])
        if "=" in line:
            for part in ForceMetrics.segment_parts(line):
                if match := ForceMetrics.SEGMENT_PARAMETER.match(part):
                    name, value = match.groups()
                    if name == "EDIFFG" and not self.frames and not header.in_echo:
                        # A one-digit OUTCAR parameter is often rounded. Use
                        # only an unambiguous, compatible echo from this run.
                        exact = header.echo.get(name)
                        if (exact and name not in header.prior_echo
                                and within_print_resolution(name, exact, value, "outcar.parameters")):
                            value = exact
                    if self.frames and self.params.get(name) != value:
                        self._finish()
                        self.header_settings = OutcarSettings()
                    self.params[name] = value
        self.grid.consume(line)
        if match := _WARNING.search(line):
            self.warnings[match[1].upper()] += 1
        if iteration:
            ionic, electronic = map(int, iteration.groups())
            if electronic == 1 or ionic != self.ionic:
                if self.ionic is not None and ionic <= self.ionic:
                    self._finish()
                self._reset()
                self.ionic = ionic
            else:
                self._reset_electronic_observations()
            self.iterations = electronic
        if "TOTAL-FORCE" in line.upper() and forces.block_iteration is None and (
            self.ionic is not None or self.bound is not None
        ):
            # ForceMetrics consumes each iteration marker once, even for a
            # truncated table. A later orphan table cannot reuse its SCF data.
            self.ionic = None
            self._reset()
        if ElectronicCycleTracker.failure_marker(line):
            self.converged = False
        elif "EDIFF is reached" in line:
            self.converged = True
        if match := _OUTCAR_MAGNETIZATION_RECORD.search(line):
            self.mag = outcar_cell_moment(match)
        if match := _RMS.search(line):
            self.rms = _number(match[1])
        if line.strip() == "magnetization (x)":
            self.moments = []
            self.reading_moments = True
        elif line.strip() in {"magnetization (y)", "magnetization (z)"}:
            self.vector_moments = True
            self.reading_moments = False
        elif self.reading_moments and self.moments is not None:
            fields = line.split()
            if fields and fields[0].isdigit():
                if len(fields) < 2 or int(fields[0]) != len(self.moments) + 1:
                    self.moments = None
                    self.reading_moments = False
                else:
                    self.moments.append(_number(fields[-1]))
            elif self.moments:
                self.reading_moments = False
        if energy is not None:
            if self.bound is not None:
                self.bound["free_energy_ev"] = energy
            else:
                self.energies.append(energy)
        if self.bound is not None and sample and sample[0] == "LOOP+":
            self.bound["wall_seconds"] = sample[1]
        if forces.steps and forces.steps != self.last_step:
            self._frame(forces, cell)

    def _frame(self, forces, cell):
        self.last_step = forces.steps
        if self.converged:
            # Never advertise an earlier frame under the new SCF step when
            # its cell, mask or complete coordinates are unavailable.
            self.last_converged_geometry = None
        if self.segments and not self.frames:
            # Keep consumers of the same observed force history on this boundary too.
            forces.history[-1]["segment_start"] = True
        row = dict(forces.history[-1])
        # Preserve raw indexed observables even when POSCAR-based assignments fail.
        self.ads = self.requested_ads
        if forces.mask_warning == "outcar_poscar_species_mismatch":
            self.ads = set()
            row["partition_unavailable"] = forces.mask_warning
        row.update(
            ionic_iteration=self.ionic,
            scf_iterations=self.iterations,
            scf_converged=self.converged,
            scf_energy_range_ev=max(self.energies) - min(self.energies)
            if len(self.energies) > 1
            else None,
            rms_total=self.rms,
            cell_magnetization_mu_b=self.mag,
            wall_seconds=None,
            free_energy_ev=None,
            repeated_geometry=None,
            max_displacement_ang=None,
        )
        if self.frames and not _adjacent(self.frames[-1], row):
            self._reset_motion()
            self.last_converged_geometry = None
        indices = set(range(1, len(forces.last) + 1))
        if not self.ads.issubset(indices):
            raise ValueError("adsorbate_index_out_of_range")
        if self.bonds and any(max(b["i_1based"], b["j_1based"]) > len(forces.last) for b in self.bonds):
            raise ValueError("bond_atom_index_invalid")
        row["force_scf_status"] = (
            "unconfirmed" if self.converged is None else "converged" if self.converged else "failed"
        )
        if self.ads and row.get("active_max_force_atom_1based"):
            row["active_max_force_region"] = (
                "adsorbate" if row["active_max_force_atom_1based"] in self.ads else "substrate"
            )
        if forces.last_positions:
            if (
                self.capture_reference and self.force_headers == forces.steps == self.ionic == 1
                and self.converged is True and cell and forces.mask and not forces.mask_warning
                and len(self.elements) == len(self.counts) and sum(self.counts) == len(forces.last)
            ):
                self.reference = {
                    "geometry": {
                        "cell_angstrom": cell,
                        "positions_angstrom": forces.last_positions,
                        "species": [el for el, n in zip(self.elements, self.counts, strict=True) for _ in range(n)],
                        "pbc": [True] * 3,
                    },
                    "active_mask": forces.mask,
                    "force_basis": "raw",
                    "forces_ev_per_angstrom": forces.last,
                }
            if ((self.capture_geometry or self.reference is not None)
                    and self.converged and cell and forces.mask and not forces.mask_warning):
                self.last_converged_geometry = {
                    "step": forces.steps,
                    "ionic_iteration": self.ionic,
                    "cell_ang": cell,
                    "positions_ang": forces.last_positions,
                    "free_mask": forces.mask,
                    "species_source": "POSCAR, same atom order required",
                    "scope": "review_geometry_only",
                }
            key = hashlib.sha256(repr((cell, forces.last_positions)).encode()).digest()
            row["repeated_geometry"] = key in self.seen
            self.seen.add(key)
            valid_cell = bool(cell)
            move = None
            step_vectors = None
            if cell and (self.ads or self.bonds or self.previous):
                import numpy as np
                from ase.geometry import find_mic

                valid_cell = np.isfinite(cell).all() and np.linalg.matrix_rank(cell) == 3
                if valid_cell:
                    xyz = np.asarray(forces.last_positions)
                    if self.ads and self.ads != indices:
                        row["adsorbate_nearest_other"] = _nearest_interface(xyz, cell, self.ads, forces.last)
                    if self.bonds:
                        vectors = [xyz[b["i_1based"] - 1] - xyz[b["j_1based"] - 1] for b in self.bonds]
                        row["bond_distances_ang"] = find_mic(np.asarray(vectors), cell)[1].tolist()
                    if self.previous and len(self.previous) == len(xyz):
                        vectors, moves = find_mic(xyz - self.previous, cell)
                        row["max_displacement_ang"] = float(max(moves))
                        if row["max_displacement_ang"] > 0:
                            row["max_displacement_atom_1based"] = int(np.argmax(moves)) + 1
                        if self.previous_cell is not None and np.array_equal(self.previous_cell, cell):
                            step_vectors = vectors
                            length = float(np.linalg.norm(vectors))
                            row["configuration_move_ang"] = length
                            if length:
                                move = vectors.ravel() / length
                                if self.previous_move is not None:
                                    row["move_cosine"] = float(np.clip(
                                        move @ self.previous_move, -1., 1.
                                    ))
                                    row["two_step_return"] = key == self.previous_keys[0]
                        if self.ads:
                            for group, selected in (("adsorbate", True), ("substrate", False)):
                                row[group + "_max_displacement_ang"] = max(
                                    (float(d) for i, d in enumerate(moves, 1) if (i in self.ads) == selected),
                                    default=None,
                                )
            if step_vectors is None or not self.ads or len(self.ads) >= len(forces.last):
                self.displacements = None
            else:
                if self.displacements is None:
                    self.motion_start = self.frames[-1]["step"]
                    self.displacements = step_vectors.copy()
                else:
                    self.displacements += step_vectors
                row["substrate_motion"] = _substrate_motion(
                    self.displacements, self.ads, self.normal,
                    forces.mask if not forces.mask_warning else None, self.motion_start,
                )
            self.previous = forces.last_positions if valid_cell else None
            self.previous_cell = cell if valid_cell else None
            self.previous_move = move
            self.previous_keys = (*self.previous_keys[-1:], key)
        else:
            self._reset_motion()
        if forces.mask and not forces.mask_warning:
            if forces.last_active:
                row["active_l2_ev_per_ang"] = math.hypot(*forces.last_active)
            fixed = [
                math.hypot(*f) for f, m in zip(forces.last, forces.mask, strict=True) if not any(m)
            ]
            row["fixed_raw_max_ev_per_ang"] = max(fixed, default=None)
            if self.ads:
                for group, group_ids in (
                    ("adsorbate", self.ads),
                    ("substrate", indices - self.ads),
                ):
                    row[group + "_active_max_ev_per_ang"] = max(
                        (forces.last_active[i - 1] for i in group_ids
                         if forces.last_active and any(forces.mask[i - 1])),
                        default=None,
                    )
        if self.ads and self.normal:
            row["adsorbate_normal_force_ev_per_ang"] = sum(
                sum(v * n for v, n in zip(forces.last[i - 1], self.normal, strict=True))
                for i in self.ads
            )
        if (
            self.moments
            and len(self.moments) == len(indices)
            and None not in self.moments
            and self.ads
        ):
            row["adsorbate_site_moments_mu_b"] = {
                str(i): self.moments[i - 1] for i in sorted(self.ads)
            }
            vector = self.vector_moments or any(
                self.params.get(tag, "").strip(".").upper() in {"TRUE", "T", "1"}
                for tag in ("LNONCOLLINEAR", "LSORBIT")
            )
            projection = "adsorbate_projected_x_mu_b" if vector else "adsorbate_projected_moment_mu_b"
            row[projection] = sum(row["adsorbate_site_moments_mu_b"].values())
        self.frames.append(row)
        self.bound = row

    def verify_grid(self, path, structure):
        # This is a comparison with the local deck, not proof of submitted bytes.
        if path.is_symlink():
            return self.grid.compare(None, None)
        if path.is_file():
            try:
                from pymatgen.io.vasp.inputs import Kpoints

                expected = Kpoints.from_file(path)
                if expected.num_kpts == 0 and expected.style.name in {"Gamma", "Monkhorst"}:
                    return self.grid.compare({
                        "mesh": list(expected.kpts[0]), "shift": list(expected.kpts_shift),
                        "centering": expected.style.name,
                    }, "KPOINTS")
            except (OSError, IndexError, ValueError, TypeError, ImportError):
                pass
            return self.grid.compare(None, "KPOINTS")
        incar = path.with_name("INCAR")
        try:
            if (path.exists() or incar.is_symlink() or not incar.is_file() or incar.stat().st_size > 2_000_000):
                return self.grid.compare(None, None)
            raw = incar.read_bytes()
            if b"KSPACING" not in raw.upper():
                return self.grid.compare(None, None)
            if structure.is_symlink() or not structure.is_file() or structure.stat().st_size > 8_000_000:
                return self.grid.compare(None, None)
            from pymatgen.io.vasp.inputs import Poscar

            atoms = Poscar.from_str(structure.read_text(encoding="utf-8")).structure
            prediction = native_spacing_prediction(raw, atoms.lattice.matrix.tolist(), atoms.frac_coords.tolist())
        except (OSError, IndexError, ValueError, TypeError, ImportError, OverflowError):
            return self.grid.compare(None, None)
        return self.grid.compare(prediction, "INCAR.KSPACING")

    def result(self, forces, directory, structure=None):
        latest = bool(forces.latest_complete and self.bound is not None)
        last = self.bound if latest else None
        threshold = _number(self.params.get("EDIFFG"))
        force = last.get("active_max_force_ev_per_ang") if last else None
        geometry = self.last_converged_geometry
        current = bool(self.frames)
        last_scf_frame = next(
            (r for r in reversed(contiguous_force_window(self.frames))
             if r["scf_converged"] is True), None
        )
        # A new electronic iteration invalidates the prior endpoint, not the
        # completed prefix. Never infer SCF failure from a missing EDIFF line.
        pending = None
        if self.bound is None and self.ionic and self.iterations:
            pending = {
                "ionic_iteration": self.ionic, "electronic_iteration": self.iterations,
                "scf_converged": self.converged,
            }
        self._finish()
        remaining, advice = prefix_assessment(self.segments[-1] if current else None, latest)
        grid = self.verify_grid(directory / "KPOINTS", structure or directory / "POSCAR")
        grid["comparison_basis"] = "current_files" if grid["input_source"] else None
        reference = None
        if self.reference and grid["status"] != "mismatch":
            import numpy as np
            from ase.geometry import find_mic
            from ase.io import read

            try:
                atoms = read(
                    structure or directory / "POSCAR", format="vasp", do_not_split_by_at_sign=True
                )
                first = self.reference["geometry"]
                # Bind the input mask to the first printed geometry. A restart
                # POSCAR often has identical species but different coordinates.
                if (
                    atoms.get_chemical_symbols() == first["species"]
                    and np.allclose(atoms.cell, first["cell_angstrom"], rtol=0, atol=2e-5)
                ):
                    _, distances = find_mic(atoms.positions - first["positions_angstrom"], atoms.cell)
                    if np.all(distances <= 2e-5):
                        reference = self.reference
            except (OSError, ValueError, IndexError, KeyError, RuntimeError, StopIteration, np.linalg.LinAlgError):
                pass
        return {
            "schema_version": "vasp.ionic-health.v1",
            "execution": self.execution,
            "kpoints": grid,
            **({"first_force_reference": reference} if self.capture_reference else {}),
            "complete_steps": forces.steps,
            "current_segment_has_frames": current,
            "latest_frame_confirmed": latest,
            "outcar_iteration_without_force_frame": pending,
            "endpoint_scf_converged": last.get("scf_converged") if last else None,
            "endpoint_force_below_negative_ediffg": force < -threshold
            if force is not None and threshold is not None and threshold < 0
            else None,
            "last_converged_geometry": geometry if self.capture_geometry or reference else None,
            **({"substrate_motion_scope": (
                "Equal-weight mean over all non-adsorbates, including fixed atoms. Sum of successive "
                "3D minimum-image moves from the first contiguous, same-cell force step in this "
                "segment; assumes consistent atom order and short steps. Residuals exclude translation "
                "only. Not a clean-slab comparison or a reconstruction verdict."
            )} if self.ads else {}),
            "segments": self.segments,
            "warning_counts": dict(self.warnings),
            "surface_normal": self.normal,
            "adsorbate_indices_1based": sorted(self.requested_ads),
            "remaining_steps": remaining,
            "trajectory_advice": advice,
            "last_scf_converged_step": last_scf_frame["step"] if last_scf_frame else None,
            "last_scf_converged_iteration": last_scf_frame["ionic_iteration"] if last_scf_frame else None,
        }
