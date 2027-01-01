"""Read the final complete collinear local moments and force-frame coordinates."""

import math
import re

from chem_compute_core.log_stream import scan_text_log

ITERATION_START = re.compile(r"\bIteration\s+\d+\(\s*\d+\s*\)|^\s*vasp\.\d")
FERMI = re.compile(r"^\s*E-fermi\s*:\s*([^\s]+)", re.I)
MAGNETIZATION = re.compile(r"^\s*magnetization\s+\(([xyz])\)\s*$", re.I)


def final_collinear_moments(path, ions, expected_sha256=None):
    coords = []
    values = []
    fermi = None
    geometry_finished = moments_finished = False
    table_count = 0
    first_table = None
    section = None
    spinor = False

    def consume(text):
        nonlocal fermi, geometry_finished, moments_finished, section, spinor
        nonlocal first_table, table_count
        for line in text.splitlines():
            fields = line.split()
            if ITERATION_START.search(line):
                # A force frame cannot inherit projections from an earlier SCF step.
                table_count = 0
                first_table = None
                fermi = None
                coords.clear()
                values.clear()
                geometry_finished = moments_finished = False
                section = None
            if match := FERMI.match(line):
                fermi = float(match[1])
                continue
            if "POSITION" in fields and "TOTAL-FORCE" in line:
                coords.clear()
                geometry_finished = False
                section = "coordinates"
                continue
            if match := MAGNETIZATION.match(line):
                if match[1].lower() != "x":
                    spinor = True
                # A final reprint after the force frame must corroborate the
                # first table, not silently replace it.
                table_count += 1
                values.clear()
                moments_finished = False
                section = "magnetization"
                continue
            if not section or not fields or fields[0].startswith("#"):
                continue
            if section == "coordinates":
                if set(fields[0]) == {"-"} or fields[:2] == ["total", "drift:"]:
                    if coords:
                        geometry_finished = len(coords) == ions
                        section = None
                    continue
                if len(fields) < 6 or len(coords) >= ions:
                    section = None
                    continue
                xyz = [float(token) for token in fields[:3]]
                if not all(map(math.isfinite, xyz)):
                    raise ValueError("invalid_moment_frame_coordinates")
                coords.append(xyz)
                continue
            if fields[0].isdigit():
                if int(fields[0]) != len(values) + 1 or len(values) >= ions or len(fields) < 2:
                    section = None
                    continue
                value = float(fields[-1])
                if not math.isfinite(value):
                    raise ValueError("nonfinite_moment")
                values.append(value)
            elif fields[0] == "tot" and len(fields) > 1:
                total = float(fields[-1])
                moments_finished = len(values) == ions and math.isclose(
                    total, math.fsum(values), rel_tol=0, abs_tol=0.00051 * (ions + 1)
                )
                if table_count == 1 and moments_finished and not geometry_finished:
                    first_table = (tuple(values), total)
                elif table_count > 1:
                    moments_finished &= (
                        table_count == 2 and geometry_finished and first_table == (tuple(values), total)
                    )
                section = None

    source = scan_text_log(path, consume)
    if not source["source_unchanged"] or (
        expected_sha256 is not None and source["source_sha256"] != expected_sha256
    ):
        raise ValueError("magnetic_outcar_changed_or_truncated")
    if spinor:
        raise ValueError("collinear_spin_required")
    if not geometry_finished or not moments_finished or fermi is None or not math.isfinite(fermi):
        raise ValueError("complete_final_magnetization_frame_required")
    return coords, fermi, values
