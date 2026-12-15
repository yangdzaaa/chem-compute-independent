"""Read one Gaussian path direction or a minimum in one output segment."""

import re

from .family_evidence import extract_family_evidence, finite_numbers


def endpoint_record(segment, role):
    if not re.search(r"(?m)^\s*Normal termination of Gaussian", segment) or re.search(
        r"Error termination|Optimization stopped|Convergence failure", segment, re.I
    ):
        raise ValueError(role + "_gaussian_termination_invalid")
    states = set(re.findall(r"Charge\s*=\s*(-?\d+)\s+Multiplicity\s*=\s*(\d+)", segment))
    if len(states) != 1 or re.search(r"ONIOM:|Counterpoise:", segment, re.I):
        raise ValueError(role + "_ambiguous_state_or_layer")
    headers = list(re.finditer(r"(?im)^[ \t]*(?:Standard|Input) orientation:[ \t]*$", segment))
    frames = []
    for i, header in enumerate(headers):
        lines = segment[
            header.end() : headers[i + 1].start() if i + 1 < len(headers) else None
        ].splitlines()
        if len(lines) < 7 or "(Angstroms)" not in lines[2]:
            raise ValueError(role + "_invalid_orientation_header")
        nums, xyz = [], []
        for line in lines[5:]:
            if line.strip().startswith("-----"):
                break
            fields = line.split()
            if len(fields) != 6 or int(fields[0]) != len(nums) + 1:
                raise ValueError(role + "_invalid_orientation_row")
            nums.append(int(fields[1]))
            xyz.append(list(map(float, fields[3:])))
        else:
            raise ValueError(role + "_unfinished_orientation")
        frames.append((nums, xyz))
    record = {"frames": frames, "state": list(map(int, states.pop()))}
    evidence = extract_family_evidence(segment)
    if role in ("forward", "reverse"):
        points = evidence[f"irc_{role}_point_numbers"]
        marks = list(re.finditer(r"(?i)Point Number\s+(\d+)\s+in\s+(?:FORWARD|REVERSE)", segment))
        other = "reverse" if role == "forward" else "forward"
        if (
            len(points) < 2
            or evidence[f"irc_{other}_points"]
            or evidence["irc_unfinished_directions"]
            or not evidence["irc_completion_count"]
            or len(frames) < len(points)
            or points != [int(m[1]) for m in marks]
            or points[-1] - points[0] + 1 != len(points)
            or headers[-1].start() < marks[-1].end()
            or "reaction path calculation complete" not in segment[headers[-1].end() :].lower()
        ):
            raise ValueError(role + "_incomplete_or_mixed_path")
        record["points"] = points
    else:
        opt = segment.rfind("Optimization completed.")
        if (
            opt < 0
            or "Stationary point found" not in segment[opt:]
            or evidence["irc_completion_count"]
        ):
            raise ValueError(role + "_stationary_point_missing")
        record["frequencies_cm1"] = [
            v
            for row in re.findall(r"(?m)^\s*Frequencies\s+--\s*(.+)$", segment[opt:])
            for v in finite_numbers(row)
        ]
    return record
