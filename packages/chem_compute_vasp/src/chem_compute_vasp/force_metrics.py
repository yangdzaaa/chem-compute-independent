"""Final complete force blocks; historical peaks are distinct from final forces."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any


class ForceMetrics:
    # The same class is shipped to stdlib-only monitor hosts.
    SEGMENT_PARAMETER = re.compile(
        r"^\s*(NELM|IBRION|POTIM|EDIFFG?|IALGO|ALGO|ISIF|ISPIN|ENCUT|LNONCOLLINEAR|LSORBIT|"
        r"NSW|ISMEAR|SIGMA|GGA|METAGGA|PREC|LREAL|ISYM|IVDW|LASPH|LHFCALC)\s*=\s*([^;\s]+)"
    )

    @staticmethod
    def segment_parts(line: str) -> list[str]:
        # Match OutcarSettings: a semicolon inside an INCAR comment is not a new tag.
        return line.partition("#")[0].partition("!")[0].split(";")

    def __init__(
        self, mask: Sequence[Sequence[bool]] | None = None, *, capture_final_step: bool = False,
        lattice: Any = None,
    ):
        self.mask = tuple(tuple(row) for row in mask) if mask is not None else None
        if self.mask is not None and (
            not self.mask
            or any(len(row) != 3 or any(type(v) is not bool for v in row) for row in self.mask)
        ):
            raise ValueError("force_mask_invalid")
        self.rows: list[tuple[float, float, float]] | None = None
        self.last: list[tuple[float, float, float]] | None = None
        self.steps = 0
        self.pending_iteration: int | None = None
        self.block_iteration: int | None = None
        self.segment_parameters: dict[str, str] = {}
        self.segment_pending = False
        self.peak: float | None = None
        self.summary_force: float | None = None
        self.atom_count = len(self.mask) if self.mask else None
        self.latest_complete = False
        self.rejected_table: dict[str, Any] | None = None
        self.history: list[dict[str, float | int | None]] = []
        self.first: dict[str, float | int | None] | None = None
        self.capture_final_step = capture_final_step
        self.lattice = lattice
        self.require_frame_lattice = False
        self.observed_lattice = False
        self.cell_rows: list[list[float]] | None = None
        self.last_lattice = None
        self.last_active: list[float] = []
        self.mask_warning: str | None = None
        self.track_positions = capture_final_step
        self.positions: list[tuple[float, ...]] = []
        self.last_positions: list[tuple[float, ...]] = []

    @classmethod
    def from_poscar(cls, text: str, *, capture_final_step: bool = False) -> ForceMetrics:
        """Set up the direct-coordinate force projection on stdlib-only hosts."""
        mask = poscar_mask_text(text, project_lattice=True)
        if not any(0 < sum(flags) < 3 for flags in mask):
            return cls(mask, capture_final_step=capture_final_step)
        lines = text.splitlines()
        scales = [float(v) for v in lines[1].split()]
        # A single scaling factor (including the negative volume convention)
        # cannot affect vector direction. Three factors scale Cartesian axes.
        if len(scales) == 1 and math.isfinite(scales[0]) and scales[0]:
            scales = [1.0] * 3
        if len(scales) != 3 or not all(math.isfinite(v) and v > 0 for v in scales):
            raise ValueError("poscar_lattice_scale_invalid")
        lattice = [[float(v) * scales[i] for i, v in enumerate(row.split()[:3])]
                   for row in lines[2:5]]
        return cls(mask, lattice=lattice, capture_final_step=capture_final_step)

    def finish_block(self) -> None:
        rows, self.rows = self.rows, None
        positions, self.positions = self.positions, []
        self.latest_complete = False
        if rows and self.atom_count is not None and len(rows) != self.atom_count:
            self.rejected_table = {
                "row_count": len(rows),
                "expected": self.atom_count,
                "max_force_ev_per_ang": max(math.hypot(*row) for row in rows),
            }
        elif rows:
            self.last = rows
            self.last_lattice = self.lattice
            self.last_positions = positions
            self.latest_complete = True
            self.steps += 1
            values = [math.hypot(*row) for row in rows]
            value = max(values)
            self.peak = max(self.peak or 0, value)
            self.last_active = active = self.projected_norms(rows, self.lattice)
            if self.capture_final_step:
                self.history.clear()
            self.history.append(
                {
                    "step": self.steps,
                    **({"segment_start": True} if self.segment_pending else {}),
                    **({"ionic_iteration": self.block_iteration} if self.block_iteration is not None else {}),
                    "max_force_ev_per_ang": value,
                    "max_force_atom_1based": values.index(value) + 1,
                    "active_max_force_ev_per_ang": max(active) if active else None,
                    "active_max_force_atom_1based": max(
                        (i for i, flags in enumerate(self.mask or (), 1) if any(flags)),
                        key=lambda i: active[i - 1], default=None,
                    )
                    if active
                    else None,
                }
            )
            self.segment_pending = False
            if self.first is None:
                self.first = self.history[-1]
        if self.require_frame_lattice and self.lattice is not None:
            # A partially free atom's allowed subspace can rotate. Keep
            # last_lattice bound to the last complete force table, but do
            # not project the next table with the previous table's basis.
            self.lattice = []

    def consume(self, text: str) -> None:
        start = 0
        while start < len(text):
            end = text.find("\n", start + 262144) + 1 or len(text)
            for line in text[start:end].splitlines():
                self.consume_line(line)
            start = end

    def consume_line(self, line: str) -> None:
        # A cycle can end without a force table. Bind the marker once, at the
        # table header, independently of the ordinal of complete force blocks.
        if "Iteration" in line:
            marker = re.search(r"\bIteration\s+(\d{1,12})\(\s*\d+\)", line)
            self.pending_iteration = (int(marker[1]) or None) if marker else None
        elif "vasp." in line and re.match(r"^\s*vasp\.\d", line):
            self.pending_iteration = None
            self.segment_parameters.clear()
            self.segment_pending = self.steps > 0
        elif "=" in line:
            for part in self.segment_parts(line):
                parameter = self.SEGMENT_PARAMETER.match(part)
                if not parameter:
                    continue
                name, value = parameter.groups()
                if self.steps and self.segment_parameters.get(name) != value:
                    self.segment_pending = True
                self.segment_parameters[name] = value
        if "NIONS" in line:
            count = re.search(r"\bNIONS\s*=\s*(\d+)", line)
            if count:
                self.atom_count = int(count[1])
                if self.mask and self.atom_count != len(self.mask):
                    self.mask_warning = "poscar_nions_mismatch"
        if self.lattice is not None:
            if "ISIF" in line and re.search(
                r"\bISIF\s*=\s*[3-8]\b", line
            ):
                self.require_frame_lattice = True
                if not self.observed_lattice:
                    # The POSCAR basis is insufficient for a variable-cell output.
                    self.lattice = []
            if "direct lattice vectors" in line and "reciprocal lattice vectors" in line:
                self.observed_lattice = True
                self.cell_rows = []
                self.lattice = []  # incomplete header invalidates the previous basis
            elif self.cell_rows is not None:
                try:
                    self.cell_rows.append([float(v) for v in line.split()[:3]])
                except ValueError:
                    self.cell_rows = None
                if self.cell_rows is not None and len(self.cell_rows) == 3:
                    self.lattice, self.cell_rows = self.cell_rows, None
        if "TOTAL-FORCE" in line.upper():
            # A new header cannot complete a truncated previous block.
            self.block_iteration, self.pending_iteration = self.pending_iteration, None
            self.rows = []
            self.positions = []
            self.latest_complete = False
            self.rejected_table = None
            self.summary_force = None
            return
        if self.rows is not None:
            parts = line.split()
            if len(parts) == 7 and parts[0].isdigit() and int(parts[0]) == len(self.rows) + 1:
                parts = parts[1:]
            if len(parts) == 6:
                try:
                    values = tuple(float(v) for v in parts)
                except ValueError:
                    values = ()
                if len(values) == 6 and all(math.isfinite(v) for v in values):
                    self.rows.append((values[3], values[4], values[5]))
                    if self.track_positions:
                        self.positions.append(values[:3])
                    return
            # Some NEB extracts omit the dashed rule before the drift footer.
            separator = set(line.strip()) <= {"-"} or line.lstrip().startswith("total drift:")
            if self.rows and separator:
                self.finish_block()
            elif not separator:
                self.rows = None
        if "FORCES" not in line.upper():
            return
        match = re.search(r"FORCES\s+max\s+atom\s+([+\-\d.Ee]+)", line, re.I)
        if match:
            try:
                value = float(match[1])
            except ValueError:
                return
            if math.isfinite(value):
                self.summary_force = value

    def projected_norms(self, rows: list[tuple[float, float, float]], lattice: Any) -> list[float]:
        if not self.mask or len(rows) != len(self.mask) or self.mask_warning:
            return []
        if lattice is not None:
            try:
                return _mobile_force_norms(rows, self.mask, lattice)
            except ValueError:
                return []
        return [
            math.hypot(*(v if free else 0 for v, free in zip(row, flags, strict=True)))
            for row, flags in zip(rows, self.mask, strict=True)
        ]

    def result(self) -> dict[str, Any]:
        # Never accept an unterminated table at EOF as a complete ionic step.
        values = [math.hypot(*row) for row in self.last or []]
        final = self.history[-1] if self.history else {}
        active = final.get("active_max_force_ev_per_ang")
        return {
            **({"force_mask_warning": self.mask_warning} if self.mask_warning else {}),
            **({"rejected_force_table": self.rejected_table} if self.rejected_table else {}),
            "max_force_ev_per_ang": max(values) if values else self.summary_force,
            "active_max_force_ev_per_ang": active,
            "max_force_atom_1based": values.index(max(values)) + 1 if values else None,
            "active_max_force_atom_1based": final.get("active_max_force_atom_1based"),
            "historical_max_force_ev_per_ang": self.peak,
            "complete_force_blocks": self.steps,
            "force_row_count": len(self.last or []),
            "latest_force_block_complete": self.latest_complete,
            "force_scope": "final_complete_block",
            "active_force_available": active is not None,
            "active_atom_count": sum(any(row) for row in self.mask) if self.mask is not None else None,
            "active_degrees_of_freedom": sum(sum(row) for row in self.mask) if self.mask is not None else None,
            "force_history_schema_version": "chem.compute.vasp.outcar-force-history.v1",
            "force_history": list(self.history),
        }


def parse_force_metrics(text: str, mask: Sequence[Sequence[bool]] | None = None) -> dict[str, Any]:
    parser = ForceMetrics(mask)
    parser.consume(text)
    return parser.result()


def max_mobile_force(forces: Any, mask: Any, cell: Any) -> float:
    """Measure the force projected into each atom's allowed lattice directions."""
    return max(_mobile_force_norms(forces, mask, cell))


def _cross(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _check_projection_cell(cell: Sequence[Sequence[float]]) -> None:
    if len(cell) != 3 or any(len(row) != 3 or not all(map(math.isfinite, row)) for row in cell):
        raise ValueError("force_projection_cell_invalid")
    volume = sum(a * b for a, b in zip(cell[0], _cross(cell[1], cell[2]), strict=True))
    if not math.isfinite(volume) or not volume:
        raise ValueError("force_projection_cell_invalid")


def _mobile_force_norms(forces: Any, mask: Any, cell: Any) -> list[float]:
    # At most six mixed flag combinations per cell. Reuse the allowed line
    # or the normal of the allowed plane instead of factoring per atom.
    _check_projection_cell(cell)
    axes = {}
    result = []
    for row, flags in zip(forces, mask, strict=True):
        key = tuple(flags)
        if all(key):
            result.append(math.hypot(*row))
        elif not any(key):
            result.append(0.0)
        else:
            if key not in axes:
                vectors = [axis for axis, free in zip(cell, key, strict=True) if free]
                axis = vectors[0] if len(vectors) == 1 else _cross(*vectors)
                norm = math.hypot(*axis)
                axes[key] = tuple(v / norm for v in axis)
            unit = axes[key]
            if sum(key) == 1:
                result.append(abs(sum(v * u for v, u in zip(row, unit, strict=True))))
            else:
                result.append(math.hypot(*_cross(row, unit)))
    return result


def check_hessian_subspace(mask: Sequence[Sequence[bool]], cell: Any, ibrion: str | None) -> None:
    """Compare relaxation and FD subspaces, not just the POSCAR flags.

    VASP Wiki, Phonons from finite differences: IBRION=5 selects Cartesian
    Hessian components. Relaxation flags select the corresponding lattice rows.
    The two spans agree iff each selected row has no frozen Cartesian component.
    """
    for flags in {tuple(row) for row in mask}:
        if all(flags):
            continue
        if ibrion == "6":
            raise ValueError("selective_displacements_require_ibrion5")
        if not any(flags):
            continue
        for axis, movable in zip(cell, flags, strict=True):
            if movable and any(abs(value) > 1e-10 * math.hypot(*axis)
                               for value, free in zip(axis, flags, strict=True) if not free):
                raise ValueError("cartesian_hessian_differs_from_relaxation_subspace")


def displacement_review(
    poscar: str, ibrion: str, *, observed_modes: int | None = None,
    planned_fixed_indices: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Compare the selective finite differences with the relaxation's allowed span."""
    blockers = []
    active = None
    preview: dict[str, Any] = {}
    try:
        geometry = ForceMetrics.from_poscar(poscar)
        if not geometry.mask:
            raise ValueError("poscar_force_mask_incomplete")
        mask = geometry.mask
        if planned_fixed_indices is not None:
            fixed = set(planned_fixed_indices)
            if not fixed.issubset(range(len(mask))):
                raise ValueError("planned_fixed_index_out_of_range")
            preview = {
                "basis_source": "planned_constraints_before_vaspkit",
                "input_components": sum(sum(row) for row in mask),
                "generated_poscar_verified": False,
            }
            mask = tuple(
                (False, False, False) if i in fixed else row for i, row in enumerate(mask)
            )
        active = sum(sum(flags) for flags in mask)
        if not active:
            blockers.append("no_active_displacements")
        elif ibrion == "5" and active < 3 * len(geometry.mask) and observed_modes and active != observed_modes:
            blockers.append("frequency_expected_modes_do_not_match_active_dof")
        if geometry.lattice is not None:
            _check_projection_cell(geometry.lattice)
        # Only mixed flags need a cell. Fully fixed atoms still require IBRION=5.
        check_hessian_subspace(mask, geometry.lattice or (), ibrion)
    except (ValueError, IndexError, TypeError) as exc:
        blockers.append(str(exc) if str(exc) in {
            "selective_displacements_require_ibrion5",
            "cartesian_hessian_differs_from_relaxation_subspace",
        } else "displacement_mask_unavailable")
    return {
        "status": "review" if blockers else "compatible",
        "requested_components": active,
        **preview,
        "ibrion": ibrion,
        "relaxation_basis": "direct",
        "displacement_basis": "cartesian",
        "blockers": blockers,
    }


def observed_displacements(
    poscar: Path, summary: dict[str, Any], *, requested_ibrion: str | None = None,
) -> dict[str, Any] | None:
    """Keep standalone spectra readable. Review known selective displacement evidence."""
    from chem_compute_vasp.calculation_analysis import frequency_frame_conflicts

    frame = frequency_frame_conflicts(summary, poscar)
    pairs = summary.get("central_difference_review")
    ibrion = str((summary.get("ionic_settings") or {}).get("IBRION", "5" if pairs else requested_ibrion))
    if pairs and not poscar.is_file():
        return {
            "status": "review", "ibrion": "5", "requested_components": None,
            "central_difference_review": pairs, "blockers": pairs["blockers"],
        }
    if ibrion not in {"5", "6"} and requested_ibrion in {"5", "6"}:
        return {"status": "review", "blockers": ["frequency_executed_ibrion_mismatch", *frame]}
    if ibrion not in {"5", "6"} or not poscar.is_file():
        return {"status": "review", "blockers": frame} if frame else None
    if poscar.is_symlink():
        return {"status": "review", "blockers": ["displacement_mask_unavailable"]}
    try:
        review = displacement_review(
            poscar.read_text(encoding="utf-8"), ibrion, observed_modes=summary.get("frequency_mode_count"),
        )
    except (OSError, UnicodeError):
        return {"status": "review", "blockers": ["displacement_mask_unavailable"]}
    if pairs:
        review["central_difference_review"] = pairs
        frame = [*frame, *pairs["blockers"]]
    if frame:
        review["blockers"].extend(frame)
        review["status"] = "review"
    if requested_ibrion and requested_ibrion != ibrion:
        review["blockers"].append("frequency_executed_ibrion_mismatch")
        review["status"] = "review"
    return review


def poscar_free_mask(path: Path, *, project_lattice: bool = False) -> tuple[tuple[bool, bool, bool], ...]:
    # Read only the existing VASP mask contract; geometry remains owned by ASE.
    return poscar_mask_text(path.read_text(encoding="utf-8"), project_lattice=project_lattice)


def poscar_mask_text(text: str, *, project_lattice: bool = False) -> tuple[tuple[bool, bool, bool], ...]:
    lines = text.splitlines()
    if len(lines) < 8:
        raise ValueError("poscar_force_mask_incomplete")
    counts_line = 5 if all(v.isdigit() for v in lines[5].split()) else 6
    count = sum(int(v) for v in lines[counts_line].split())
    cursor = counts_line + 1
    selective = lines[cursor].strip().lower().startswith("s")
    cursor += int(selective) + 1
    rows = lines[cursor : cursor + count]
    if count <= 0 or len(rows) != count:
        raise ValueError("poscar_force_mask_atom_count_invalid")
    flags = [[True] * 3 for _ in rows]
    if selective:
        for i, row in enumerate(rows):
            values = [v.upper() for v in row.split()[3:6]]
            if len(values) != 3 or any(v not in {"T", "F"} for v in values):
                raise ValueError("poscar_force_mask_flags_invalid")
            flags[i] = [v == "T" for v in values]
    # Mixed direct-coordinate constraints require a lattice projection. Full
    # frozen/free atoms are independent of the cell orientation.
    if not project_lattice and any(len(set(row)) > 1 for row in flags):
        cell = [[float(v) for v in line.split()[:3]] for line in lines[2:5]]
        if any(len(row) != 3 for row in cell) or any(
            abs(cell[i][j]) > 1e-12 for i in range(3) for j in range(3) if i != j
        ):
            raise ValueError("mixed_direct_constraints_require_axis_aligned_cell")
    return tuple((row[0], row[1], row[2]) for row in flags)
