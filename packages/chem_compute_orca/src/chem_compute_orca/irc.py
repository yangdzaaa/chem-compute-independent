"""ORCA separated path and optimized endpoint output evidence."""

import itertools
import re

from ase.data import atomic_numbers

from .results import NUMBER, printed_vibrations, without_credits


def endpoint_record(segment, role):
    segment = without_credits(segment)
    if not re.search(r"\*+\s*ORCA TERMINATED NORMALLY\s*\*+", segment) or re.search(
        r"error termination|NOT CONVERGED|QMMM|QM/MM", segment, re.I
    ):
        raise ValueError(role + "_orca_termination_or_layer_invalid")
    state = []
    for label in ("Total Charge", "Multiplicity"):
        values = set(re.findall(rf"(?im)^[ \t]*{label}[^\n]*?\.\.+\s*(-?\d+)\s*$", segment))
        if len(values) != 1:
            raise ValueError(role + "_state_missing_or_mixed")
        state.append(int(values.pop()))
    frames = []
    headers = list(re.finditer(r"(?im)^[ \t]*CARTESIAN COORDINATES \(ANGSTROEM\)[ \t]*$", segment))
    for i, header in enumerate(headers):
        nums, xyz = [], []
        block = segment[header.end() : headers[i + 1].start() if i + 1 < len(headers) else None]
        for line in block.splitlines()[2:]:
            if not line.strip():
                break
            fields = line.split()
            if len(fields) != 4:
                raise ValueError(role + "_invalid_cartesian_row")
            nums.append(atomic_numbers[fields[0].capitalize()])
            xyz.append(list(map(float, fields[1:])))
        if not nums:
            raise ValueError(role + "_empty_cartesian_frame")
        frames.append((nums, xyz))
    record = {"frames": frames, "state": state}
    route = " ".join(re.findall(r"(?m)^[ \t]*(?:\|\s*\d+>\s*)?!.*$", segment))
    if role == "single_point":
        if not frames or "THE OPTIMIZATION HAS CONVERGED" in segment:
            raise ValueError("independent_molecular_single_point_required")
        return {
            **record,
            "route": " ".join(re.findall(r"(?m)^[ \t]*(?:\|\s*\d+>\s*)?!.*$", segment)),
        }
    directions = {
        s.lower().replace("backward", "reverse")
        for s in re.findall(
            r"(?im)^[ *-]*IRC\s+(?:DIRECTION\s*[:=]?\s*)?(FORWARD|REVERSE|BACKWARD)\b", segment
        )
    }
    if role in ("optimization", "frequency"):
        if (
            not frames
            or directions
            or re.search(r"RELAXED SURFACE SCAN|QM/?MM|COUNTERPOISE", segment, re.I)
        ):
            raise ValueError(role + "_molecular_geometry_unavailable")
        opt = "THE OPTIMIZATION HAS CONVERGED" in segment
        if role == "optimization":
            if not opt:
                raise ValueError("orca_optimized_reference_unavailable")
            return {**record, "route": route}
        if opt or not re.search(r"\b(?:freq|anfreq|numfreq)\b", route, re.I):
            raise ValueError("independent_orca_frequency_required")
    if role in ("forward", "reverse"):
        steps = list(re.finditer(r"(?im)^[ *-]*IRC STEP\s+(\d+)", segment))
        points = [int(m[1]) for m in steps]
        if (
            directions != {role}
            or len(points) < 2
            or len(frames) < len(points)
            or any(b != a + 1 for a, b in itertools.pairwise(points))
            or headers[-1].start() < steps[-1].end()
            or not re.search(r"(?im)^[ *-]*IRC (?:HAS )?CONVERGED\b", segment[headers[-1].end() :])
        ):
            raise ValueError(role + "_incomplete_or_mixed_path")
        record["points"] = points
    else:
        opt = 0 if role == "frequency" else segment.rfind("THE OPTIMIZATION HAS CONVERGED")
        if opt < 0 or directions:
            raise ValueError(role + "_stationary_point_missing")
        vibration_text = segment[opt:]
        if len(re.findall(r"(?m)^\s*VIBRATIONAL FREQUENCIES\s*$", vibration_text)) != 1:
            raise ValueError("orca_single_vibrational_block_required")
        record["frequencies_cm1"] = printed_vibrations(vibration_text)["vibfreqs"]
    record["route"] = route
    if role in ("stationary", "frequency"):

        def one(pattern):
            matches = re.findall(pattern, segment, re.I)
            if len(matches) != 1:
                raise ValueError("orca_single_thermal_block_required")
            return float(matches[0].replace("D", "E"))

        record.update(
            temperature=one(r"Temperature\s+\.+\s*([\d.]+)\s+K\b"),
            pressure=one(r"Pressure\s+\.+\s*([\d.]+)\s+atm\b"),
            freeenergy=one(r"Final Gibbs free energy\s+\.+\s*([-\d.D+E]+)\s+Eh\b"),
        )
        energies = re.findall(r"FINAL SINGLE POINT ENERGY\s+([-\d.D+E]+)", segment)
        if not energies:
            raise ValueError("orca_final_energy_missing")
        record["electronic"] = float(energies[-1].replace("D", "E"))
        corrections = re.findall(rf"(?im)^\s*G-E\(el\)\s*\.+\s*({NUMBER})\s+Eh\b", segment)
        if corrections:
            if len(corrections) != 1:
                raise ValueError("orca_single_gibbs_correction_required")
            record["printed_gibbs_correction_hartree"] = float(re.sub(r"[dD]", "E", corrections[0]))
        record["quasi_rrho_printed"] = bool(
            re.search(r"quasi[- ]?rrho\s*(?:\.+|:)\s*(?:true|yes|on)", segment, re.I)
        )
    return record
