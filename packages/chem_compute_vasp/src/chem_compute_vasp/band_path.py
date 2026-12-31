"""Translate the public label-first path into VASP line-mode endpoint pairs."""

from __future__ import annotations

import math
import re

_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?", re.ASCII)


def validate_kpoints_line_path(value: object) -> tuple[list[str], list[str]]:
    if not isinstance(value, (list, tuple)):
        return [], ["line_path_must_be_a_list_of_points"]
    points: list[str] = []
    problems: list[str] = []
    previous: list[float] | None = None
    for item in value:
        if not isinstance(item, str):
            problems.append("line_path_point_must_be_text")
            continue
        if not item.strip():
            if previous is not None:
                problems.append("line_path_requires_endpoint_pairs")
            if points and points[-1]:
                points.append("")
            continue
        fields = item.split()
        if len(fields) != 4 or len(item.splitlines()) != 1:
            problems.append("line_path_point_requires_label_and_three_coordinates")
            continue
        try:
            coords = [float(field) for field in fields[1:]]
        except ValueError:
            problems.append("line_path_coordinates_must_be_numeric")
            continue
        if not all(math.isfinite(x) for x in coords):
            problems.append("line_path_coordinates_must_be_finite")
            continue
        if not all(_NUMBER.fullmatch(x) for x in fields[1:]):
            problems.append("line_path_coordinates_must_be_numeric")
            continue
        points.append(" ".join(fields))
        if previous == coords:
            problems.append("line_path_zero_length_segment")
        previous = coords if previous is None else None
    if previous is not None:
        problems.append("line_path_requires_endpoint_pairs")
    if len(points) < 2:
        problems.append("line_path_requires_at_least_two_points")
    return points, problems


def line_path_problems(path: list[str], count: object, flags: list[bool] | None) -> list[str]:
    problems = []
    if type(count) is not int or count < 1:
        problems.append("points_per_segment_must_be_positive_integer")
    elif count == 1:
        problems.append("points_per_segment_requires_both_endpoints")
    if flags is not None and (
        not any(flags)
        or any(
            float(x) != 0
            for point in path
            if point
            for active, x in zip(flags, point.split()[1:], strict=True)
            if not active
        )
    ):
        problems.append("low_dimensional_line_path_requires_periodic_axis_review")
    return problems


def render_line_path(path: list[str], count: int) -> str:
    # VASP Wiki KPOINTS: each pair is an independent segment, not a polyline.
    rows = ["Line-mode band path", str(count), "Line-mode", "reciprocal"]
    for point in path:
        if point:
            # Some readers silently omit rows starting with a plus sign.
            label, *fields = point.split()
            coords = " ".join(x.removeprefix("+") for x in fields)
            rows.append(f"{coords} ! {label}")
        else:
            rows.append("")
    return "\n".join(rows) + "\n"


def read_line_path(content: str, flags: list[bool] | None) -> tuple[dict[str, object], list[str]]:
    """Read native endpoint rows. Recover legacy label-first arguments, never pass them as native."""
    rows = content.splitlines()
    if len(rows) < 4:
        return {}, ["line_path_header_invalid"]
    try:
        count = int(rows[1].split()[0])
    except (IndexError, ValueError):
        return {}, ["line_path_header_invalid"]
    basis = rows[3].strip().lower()[:1]
    if basis not in {"r", "k", "c"}:
        return {}, ["line_path_header_invalid"]
    endpoints = []
    for i, row in enumerate(rows[4:]):
        fields = row.split()
        if not fields:
            continue
        label = row.partition("!")[2].strip().split() or fields[3:4] or [f"K{i}"]
        endpoints.append(" ".join([label[0], *fields[:3]]))
    path, problems = validate_kpoints_line_path(endpoints)
    if problems:
        legacy, errors = validate_kpoints_line_path(rows[4:])
        if errors or basis != "r":
            return {}, problems
        path, problems = legacy, ["line_path_label_first_requires_regeneration"]
    reciprocal = basis == "r"
    problems.extend(line_path_problems(path, count, flags if reciprocal else None))
    return {
        "line_path": path,
        "points_per_segment": count,
        "coordinate_system": "reciprocal" if reciprocal else "cartesian",
    }, problems
