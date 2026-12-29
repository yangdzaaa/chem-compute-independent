"""Gaussian family evidence extraction; checks data presence, never claim release."""

from __future__ import annotations

import math
import re
import sys
from typing import Any

from .state_values import PrintedState, state_integer

NUMBER = r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[DEde][+-]?\d+)?"
_SCAN_VALUE = re.compile(NUMBER)
_SCAN_HEADER = re.compile(
    rf"summary of (?:optimized|the) potential surface scan"
    rf"(?:\s*\(\s*add\s+({NUMBER})\s+to\s+energies\s*\))?\s*:?"
)
_EXCITED_LABEL = re.compile(r"^[ \t]*Excited State[ \t]+\d+[ \t]*:", re.I | re.M)
_EXCITED = re.compile(
    rf"^[ \t]*Excited State[ \t]+(\d+)[ \t]*:[^\r\n]*?[ \t]({NUMBER})[ \t]+eV"
    rf"[ \t]+({NUMBER})[ \t]+nm[ \t]+f=[ \t]*({NUMBER})(?=\s|$)", re.I | re.M,
)
_SHIELDING = re.compile(
    rf"^[ \t]*(\d+)[ \t]+([A-Z][a-z]?)[ \t]+Isotropic[ \t]*=[ \t]*({NUMBER})(?=\s|$)",
    re.I | re.M,
)
_COMPONENT = re.compile(rf"\b([XYZ]{{2}})[ \t]*=[ \t]*({NUMBER})(?=\s|$)")
IRC_STEP = re.compile(
    r"(?im)^[ \t]*Point Number[ \t]*(\d+)[ \t]+in[ \t]+(FORWARD|REVERSE)\b"
)
_IRC_POINT_LABEL = r"^[ \t]*Point Number[ \t]*:[ \t]*(\d+)"
_IRC_PATH_LABEL = r"Path Number[ \t]*:[ \t]*([12])\b"
IRC_POINT = re.compile(_IRC_POINT_LABEL, re.I | re.M)
IRC_PATH = re.compile(_IRC_PATH_LABEL, re.I)
IRC_PROGRESS_PAIR = re.compile(
    _IRC_POINT_LABEL + r"(?:[ \t]+|[ \t]*\r?\n[ \t]*)" + _IRC_PATH_LABEL + r"[ \t\r]*$",
    re.I | re.M,
)
IRC_COMPLETION = re.compile(
    r"(?im)^[ \t]*(?:Reaction path calculation complete|"
    r"Calculation of[ \t]+(?:the[ \t]+)?(FORWARD|REVERSE)[ \t]+path complete)\b"
)
IRC_DIRECTIONS = {"1": "forward", "2": "reverse"}


def irc_progress_line(line: str, previous_point: int | None):
    """Return a point and its direction, or a point awaiting its path line."""
    if point := IRC_POINT.match(line):
        rest = line[point.end():].strip()
        if path := IRC_PATH.fullmatch(rest):
            return int(point[1]), IRC_DIRECTIONS[path[1]]
        if not rest:
            return int(point[1]), None
    elif previous_point is not None and (path := IRC_PATH.fullmatch(line.strip())):
        return previous_point, IRC_DIRECTIONS[path[1]]
    return None


def finite_numbers(text: str) -> list[float]:
    values = [
        float(value.replace("D", "E").replace("d", "e")) for value in re.findall(NUMBER, text)
    ]
    return [value for value in values if math.isfinite(value)]


def _scan_values(text: str) -> list[float]:
    """Allow adjacent signed fixed-width fields, never split a second decimal point."""
    values = []
    end = 0
    for match in _SCAN_VALUE.finditer(text):
        if text[end:match.start()].strip() or (
            end and match.start() == end and match[0][0] not in "+-"
        ):
            return []
        value = float(match[0].lower().replace("d", "e"))
        if not math.isfinite(value) or (not value and re.search("[1-9]", re.split("[edED]", match[0])[0])):
            return []
        values.append(value)
        end = match.end()
    return [] if text[end:].strip() else values


def _extract_chunk_evidence(text: str) -> dict[str, Any]:
    lower = text.lower()
    excited = [
        (int(i), *(float(v.upper().replace("D", "E")) for v in (e, nm, f)))
        for i, e, nm, f in _EXCITED.findall(text)
    ]
    malformed = len(_EXCITED_LABEL.findall(text)) - len(excited)
    shieldings = _SHIELDING.findall(text)
    return {
        "irc_completion_count": len(IRC_COMPLETION.findall(text)),
        "excited_state_count": len(excited),
        "invalid_excited_state_count": malformed + sum(
            not all(map(math.isfinite, (e, nm, f))) or i < 1 or e <= 0 or nm <= 0 or f < 0
            for i, e, nm, f in excited
        ),
        "excited_state_preview": [
            {
                "state": i,
                "energy_ev": e if math.isfinite(e) else None,
                "wavelength_nm": nm if math.isfinite(nm) else None,
                "oscillator_strength": f if math.isfinite(f) else None,
            }
            for i, e, nm, f in excited[-12:]
        ],
        "nmr_shielding_header": "magnetic shielding" in lower and "ppm" in lower,
        "nmr_isotropic_count": len(shieldings),
        "nmr_isotropic_preview": [
            {"atom_number": int(index), "element": element, "shielding_ppm": finite[0]}
            for index, element, value in shieldings[-12:] if (finite := finite_numbers(value))
        ],
        "nmr_tensor_component_count": len(_COMPONENT.findall(text)),
        "counterpoise_corrected_energy_hartree": _last_value(
            text, rf"Counterpoise corrected energy\s*=\s*({NUMBER})"
        ),
        "bsse_energy_hartree": _last_value(text, rf"BSSE energy\s*=\s*({NUMBER})"),
        "oniom_extrapolated_energy_hartree": _last_value(
            text, rf"ONIOM:\s*extrapolated energy\s*=\s*({NUMBER})"
        ),
        "oniom_layer_energy_count": len(
            re.findall(rf"ONIOM:\s*gridpoint.*?energy:\s*{NUMBER}", text, re.I)
        ),
    }


def _last_value(text: str, pattern: str) -> float | None:
    matches = re.findall(pattern, text, re.I)
    if not matches:
        return None
    value = float(matches[-1].replace("D", "E").replace("d", "e"))
    return value if math.isfinite(value) else None


def merge_family_evidence(total: dict[str, Any], part: dict[str, Any]) -> None:
    for key, value in part.items():
        if isinstance(value, bool):
            total[key] = total.get(key, False) or value
        elif key.endswith("_count") or key.endswith("_points"):
            total[key] = total.get(key, 0) + value
        elif isinstance(value, list):
            total[key] = (total.get(key, []) + value)[-12:]
        elif value is not None:
            total[key] = value


class FamilyEvidenceScanner:
    """Keep scan/tensor context across buffers without retaining the full log."""

    def __init__(self) -> None:
        self.evidence: dict[str, Any] = {}
        self._state = PrintedState()
        self._segments: list[dict[str, Any]] = []
        self._table: dict[str, Any] | None = None
        self._columns: list[int] = []
        self._coordinate_rows: list[dict[str, Any]] = []
        self._point: int | None = None
        self._expected: int | None = None
        self._scan_inventory_changed = False
        self._point_gap = False
        self._completed: set[int] = set()
        self._failed: set[int] = set()
        self._tail = ""
        self._tensor: set[str] | None = None
        self._tensor_invalid = False
        self._incomplete_tensors = 0
        self._layers: dict[int, dict[str, Any]] = {}
        self._layer_error = False
        self._extrapolated = None
        self._irc_points: dict[str, set[int]] = {"forward": set(), "reverse": set()}
        self._irc_pending: set[str] = set()
        self._irc_progress_point: int | None = None
        self._irc_progress_points: dict[str, set[int]] = {}
        self._irc_explicit_step = False
        self._irc_attempt = None
        self._cp_energy: float | None = None
        self._bsse: float | None = None
        self._fragment_sum: float | None = None

    def consume(self, text: str) -> None:
        lines = (self._tail + text).splitlines(keepends=True)
        self._tail = lines.pop() if lines and not lines[-1].endswith(("\n", "\r")) else ""
        self._consume_lines("".join(lines))

    def _consume_lines(self, text: str) -> None:
        part = _extract_chunk_evidence(text)
        for line in text.splitlines():
            lower = line.lower()
            if lower.lstrip().startswith("charge"):
                self._state.observe(line)
            if (
                self._irc_progress_point is not None or "point number" in lower
                or "path complete" in lower or "path calculation complete" in lower
                or "pes minimum detected" in lower
            ):
                self._irc_line(line)
            if "oniom:" in lower:
                point = re.search(r"oniom:\s*gridpoint\s+(\d+)", lower)
                if point:
                    index = int(point[1])
                    self._extrapolated = None
                    self.evidence["oniom_gridpoints"] = []
                    roles = re.search(r"method:\s*(\w+)\s+system:\s*(\w+)", lower)
                    energy = _last_value(line, rf"energy:\s*({NUMBER})")
                    if energy is None or not roles or index in self._layers:
                        self._layer_error = True
                    else:
                        self._layers[index] = {
                            "index": index,
                            "method": roles[1],
                            "system": roles[2],
                            "energy_hartree": energy,
                        }
                elif "extrapolated energy" in lower:
                    self._extrapolated = _last_value(line, rf"extrapolated energy\s*=\s*({NUMBER})")
                    self.evidence["oniom_gridpoints"] = list(self._layers.values())
                    self.evidence["oniom_grid_error"] = self._layer_error
                    self._layers.clear()
                    self._layer_error = False
            if "counterpoise:" in lower or "counterpoise corrected energy" in lower:
                self.evidence["counterpoise_detected"] = True
                if "doing" in lower:
                    self._cp_energy = self._bsse = self._fragment_sum = None
            if "counterpoise corrected energy" in lower:
                self._cp_energy = _last_value(line, rf"corrected energy\s*=\s*({NUMBER})")
                self._bsse = self._fragment_sum = None
            if "bsse energy" in lower:
                self._bsse = _last_value(line, rf"BSSE energy\s*=\s*({NUMBER})")
            if "sum of fragments" in lower:
                self._fragment_sum = _last_value(line, rf"sum of fragments\s*=\s*({NUMBER})")
            self._scan_line(lower.strip())
            if "isotropic" in lower and re.search(r"\bisotropic\s*=", lower):
                self._finish_tensor()
                self._tensor = set()
                record = _SHIELDING.match(line)
                self._tensor_invalid = not (record and int(record[1]) > 0 and finite_numbers(record[3]))
            if self._tensor is not None:
                for name, value in _COMPONENT.findall(line):
                    if name in self._tensor or not math.isfinite(float(value.upper().replace("D", "E"))):
                        self._tensor_invalid = True
                    self._tensor.add(name)
                if len(self._tensor) == 9:
                    self._finish_tensor()
        merge_family_evidence(self.evidence, part)

    def _irc_line(self, line: str) -> None:
        previous_point = self._irc_progress_point
        self._irc_progress_point = None
        if step := IRC_STEP.match(line):
            direction = step[2].lower()
            self._irc_points[direction].add(int(step[1]))
            self._irc_attempt = (direction, int(step[1]))
            self._irc_pending.add(direction)
            self._irc_explicit_step = True
        elif self._irc_attempt and "pes minimum detected" in line.lower():
            direction, number = self._irc_attempt
            self._irc_points[direction].discard(number)
            self._irc_attempt = None
        elif progress := irc_progress_line(line, previous_point):
            point, direction = progress
            if direction is None:
                self._irc_progress_point = point
            else:
                points = self._irc_progress_points.setdefault(direction, set())
                if point:
                    points.add(point)
        elif complete := IRC_COMPLETION.match(line):
            self._irc_attempt = None
            if complete[1]:
                direction = complete[1].lower()
                if not self._irc_explicit_step and self._irc_progress_points.keys() == {direction}:
                    self._irc_points[direction].update(self._irc_progress_points[direction])
                self._irc_pending.discard(direction)
            else:
                self._irc_pending.clear()
            self._irc_progress_points.clear()
            self._irc_explicit_step = False

    def _scan_line(self, line: str) -> None:
        if "on scan point" in line:
            step = re.search(r"on scan point\s+(\d{1,9})\s+out of\s+(\d{1,9})\b(?!\.\d)", line)
            if step is None:
                self._scan_inventory_changed = True
                self._table = None
                return
            point, expected = map(int, step.groups())
            self._point_gap |= point != 1 if self._point is None else point not in (self._point, self._point + 1)
            self._scan_inventory_changed |= (
                not 1 <= point <= expected or (self._expected is not None and expected != self._expected)
            )
            self._completed.discard(point)
            self._failed.discard(point)
            self._point, self._expected = point, expected
            self._table = None
            return
        if line.startswith("optimization completed") and self._point is not None:
            self._completed.add(self._point)
        if line.startswith(("optimization stopped", "number of steps exceeded")) and self._point is not None:
            self._failed.add(self._point)
        if line.startswith(
            ("summary of optimized potential surface scan", "summary of the potential surface scan")
        ):
            optimized = "optimized" in line
            header = _SCAN_HEADER.fullmatch(line)
            offsets = _scan_values(header[1] or "0") if header else []
            offset = offsets[0] if offsets else None
            self._table = {
                "format": "optimized" if optimized else "unrelaxed",
                "offset_hartree": offset,
                "expected_count": self._expected if optimized else None,
                "points": [],
                "malformed": offset is None,
            }
            if optimized and (self._scan_inventory_changed or self._point_gap):
                self._table["invalid_row"] = True
            self._segments.append(self._table)
            self._columns = []
            self._coordinate_rows = []
            self._point = self._expected = None
            self._scan_inventory_changed = False
            self._point_gap = False
            self._convergence = self._completed - self._failed
            self._completed = set()
            self._failed.clear()
            return
        table = self._table
        if table is None:
            return
        if not line or "termination" in line or "scf done:" in line:
            self._table = None
            return
        coordinates = None
        if table["format"] == "optimized":
            if re.fullmatch(r"\d+(?:\s+\d+)*", line):
                if self._columns:
                    table["invalid_row"] = True
                self._columns = list(map(int, line.split()))
                self._coordinate_rows = []
                table["malformed"] = True
                return
            if self._coordinate_rows and (coord := re.fullmatch(r"([a-z]+\d+)(?:\s+(.+))?", line)):
                name = coord[1].upper()
                values = _scan_values(coord[2] or "")
                if (
                    len(values) != len(self._coordinate_rows)
                    or name in self._coordinate_rows[0]["coordinates"]
                ):
                    table["invalid_row"] = True
                    return
                for row, number in zip(self._coordinate_rows, values, strict=True):
                    row["coordinates"][name] = number
                return
            if not re.match(r"^eigenvalues\s+--", line):
                return
            if not self._columns:
                table["invalid_row"] = True
                return
            numbers = line.split("--", 1)[1]
            values = _scan_values(numbers)
            ids = self._columns
            self._columns = []
            if len(values) != len(ids):
                table["invalid_row"] = True
                return
            table["malformed"] = table["offset_hartree"] is None
        elif row := re.fullmatch(r"(\d+)\s+(.+)", line):
            tokens = row[2].split()
            values = _scan_values(row[2])
            if (
                len(values) < 2 or len(values) != len(tokens)
                or any(not re.fullmatch(NUMBER, token) for token in tokens)
                or ("coordinate_labels" in table and len(values) != len(table["coordinate_labels"]) + 1)
            ):
                table["invalid_row"] = True
                return
            ids = [int(row[1])]
            coordinates = values[:-1]
            values = values[-1:]
        elif re.match(r"^[-+.\d]", line):
            table["invalid_row"] = True
            return
        else:
            fields = line.split()
            if not table["points"] and len(fields) >= 3 and fields[0] == "n" and fields[-1] in ("energy", "scf"):
                labels = [name.upper() for name in fields[1:-1]]
                if "coordinate_labels" in table or len(set(labels)) != len(labels):
                    table["invalid_row"] = True
                else:
                    table["coordinate_labels"] = labels
            if table["points"]:
                self._table = None
            return
        for number, value in zip(ids, values, strict=True):
            total = value + table["offset_hartree"] if table["offset_hartree"] is not None else None
            if total is not None and not math.isfinite(total):
                total = None
                table["invalid_row"] = True
            point = {
                "point": number,
                "raw_hartree": value,
                "energy_hartree": total,
                "converged": True if number in self._convergence and coordinates is None else None,
            }
            if coordinates is not None:
                point["coordinates"] = coordinates
            else:
                point["coordinates"] = {}
                self._coordinate_rows.append(point)
            table["points"].append(point)

    def _finish_tensor(self) -> None:
        if self._tensor is not None and (len(self._tensor) != 9 or self._tensor_invalid):
            self._incomplete_tensors += 1
        self._tensor = None

    def result(self) -> dict[str, Any]:
        if self._tail:
            self._consume_lines(self._tail)
            self._tail = ""
        result = dict(self.evidence)
        result["multiplicity"] = self._state.value[1] if self._state.value else None
        result["oniom_extrapolated_energy_hartree"] = self._extrapolated
        if "oniom_gridpoints" in result:
            rows = result["oniom_gridpoints"]
            roles = {(r["method"], r["system"]) for r in rows}
            two = {("low", "real"), ("low", "model"), ("high", "model")}
            three = {
                ("low", "real"),
                ("low", "intermediate"),
                ("medium", "intermediate"),
                ("medium", "model"),
                ("high", "model"),
            }
            result["oniom_layers_complete"] = bool(
                not result.get("oniom_grid_error")
                and len(roles) == len(rows)
                and roles in (two, three)
                and sorted(r["index"] for r in rows) == list(range(1, len(rows) + 1))
                and self._extrapolated is not None
            )
            if result["oniom_layers_complete"]:
                subtract = (
                    {("low", "model")}
                    if roles == two
                    else {("low", "intermediate"), ("medium", "model")}
                )
                reconstructed = sum(
                    (-1 if (r["method"], r["system"]) in subtract else 1) * r["energy_hartree"]
                    for r in rows
                )
                result["oniom_reconstructed_hartree"] = reconstructed
                result["oniom_residual_hartree"] = self._extrapolated - reconstructed
                result["oniom_tolerance_hartree"] = 3e-6
                result["oniom_layers_complete"] = (
                    abs(result["oniom_residual_hartree"]) <= result["oniom_tolerance_hartree"]
                )
        pending = set(self._irc_pending)
        if not self._irc_explicit_step:
            pending.update(self._irc_progress_points)
        for direction, points in self._irc_points.items():
            if not self._irc_explicit_step:
                points = points | self._irc_progress_points.get(direction, set())
            result[f"irc_{direction}_points"] = len(points)
            result[f"irc_{direction}_point_numbers"] = sorted(points)
        result["irc_unfinished_directions"] = sorted(pending)
        result["counterpoise_corrected_energy_hartree"] = self._cp_energy
        result["bsse_energy_hartree"] = self._bsse
        if self._cp_energy is not None and self._fragment_sum is not None:
            result["fragment_sum_hartree"] = self._fragment_sum
            result["cp_interaction_energy_hartree"] = self._cp_energy - self._fragment_sum
        energies = []
        for table in self._segments:
            rows = table["points"]
            expected = table["expected_count"] or len(rows)
            table["complete"] = (
                bool(rows)
                and table is not self._table
                and not table["malformed"]
                and not table.get("invalid_row")
                and len(rows) == expected
                and all(row["point"] == i for i, row in enumerate(rows, 1))
                and (
                    table["format"] != "optimized"
                    or all(
                        row["coordinates"].keys() == rows[0]["coordinates"].keys() for row in rows
                    )
                )
                and all(len(row["coordinates"]) == len(rows[0]["coordinates"]) for row in rows)
            )
            energies.extend(row["energy_hartree"] for row in rows)
        if self._point is not None:
            completed = self._completed - self._failed
            prefix = 0
            while prefix + 1 in completed:
                prefix += 1
            result["scan_progress"] = {
                "current_point": self._point, "expected_points": self._expected,
                "completed_prefix": prefix, "current_failed": self._point in self._failed,
                "sequence_consistent": not self._point_gap and not self._scan_inventory_changed,
            }
        result.update(
            scan_summary=bool(self._segments),
            scan_pending=self._point is not None or self._scan_inventory_changed,
            scan_energy_count=len(energies),
            scan_energy_preview_hartree=energies[-12:],
            scan_segments=self._segments,
        )
        result["nmr_incomplete_tensor_count"] = self._incomplete_tensors + int(
            self._tensor is not None and (len(self._tensor) != 9 or self._tensor_invalid)
        )
        return result


def extract_family_evidence(text: str) -> dict[str, Any]:
    scanner = FamilyEvidenceScanner()
    scanner.consume(text)
    return scanner.result()


def _consistent_state(parsed: dict[str, Any], evidence: dict[str, Any]) -> bool:
    if parsed.get("invalid_printed_state"):
        return False
    try:
        if parsed.get("charge") is not None:
            state_integer(parsed["charge"], "charge")
        labels = {
            state_integer(row[key], "multiplicity")
            for row in (parsed, evidence)
            for key in ("multiplicity", "spin_multiplicity")
            if row.get(key) is not None
        }
    except ValueError:
        return False
    return len(labels) <= 1


def _spin_matches(value: object, expected: float, tolerance: float) -> bool:
    if isinstance(value, bool) or not isinstance(value, (str, float, int)):
        return False
    try:
        observed = float(value)
    except (ValueError, OverflowError):
        return False
    return math.isfinite(observed) and abs(observed - expected) <= tolerance


def family_blockers(kind: str, parsed: dict[str, Any], arguments: dict[str, Any]) -> list[str]:
    evidence = parsed.get("family_evidence") or {}
    if not isinstance(evidence, dict):
        return ["invalid_gaussian_family_evidence"]
    # ONIOM and counterpoise can print distinct layer/fragment states.
    if kind not in {"oniom", "counterpoise"} and not _consistent_state(parsed, evidence):
        return ["gaussian_printed_state_invalid_or_mixed"]
    blockers = []
    if kind == "irc":
        directions = arguments.get("irc_directions") or ["forward", "reverse"]
        if not directions or any(
            direction not in {"forward", "reverse"} for direction in directions
        ):
            return ["invalid_irc_directions"]
        for direction in directions:
            if evidence.get(f"irc_{direction}_points", 0) < 2:
                blockers.append(f"irc_{direction}_path_points_missing")
            if direction in evidence.get("irc_unfinished_directions", []):
                blockers.append(f"irc_{direction}_completion_missing")
        if evidence.get("irc_completion_count", 0) < 1:
            blockers.append("irc_path_completion_missing")
    elif kind == "scan":
        if not evidence.get("scan_summary") or evidence.get("scan_energy_count", 0) < 2:
            blockers.append("scan_point_energy_summary_missing")
        if evidence.get("scan_pending") or not evidence.get("scan_segments") or any(
            not segment["complete"] for segment in evidence["scan_segments"]
        ):
            blockers.append("scan_table_incomplete")
        if any(
            row["converged"] is not True
            for segment in evidence.get("scan_segments", [])
            if segment["format"] == "optimized"
            for row in segment["points"]
        ):
            blockers.append("scan_point_convergence_unverified")
    elif kind == "tddft":
        states = evidence.get("excited_state_preview", [])
        if (
            not states
            or evidence.get("invalid_excited_state_count", 0)
            or any(
                not math.isfinite(s["energy_ev"])
                or not math.isfinite(s["oscillator_strength"])
                or s["energy_ev"] <= 0
                or s["oscillator_strength"] < 0
                for s in states
            )
        ):
            blockers.append("excitation_energies_and_strengths_missing_or_invalid")
    elif kind == "nmr":
        count = evidence.get("nmr_isotropic_count", 0)
        if (
            not evidence.get("nmr_shielding_header")
            or not count
            or evidence.get("nmr_incomplete_tensor_count", 0)
            or evidence.get("nmr_tensor_component_count", 0) < 9 * count
        ):
            blockers.append("nmr_shielding_tensor_incomplete")
    elif kind == "counterpoise":
        if any(
            evidence.get(field) is None
            for field in ("counterpoise_corrected_energy_hartree", "bsse_energy_hartree")
        ):
            blockers.append("counterpoise_corrected_energy_or_bsse_missing")
    elif kind == "oniom":
        if evidence.get("oniom_extrapolated_energy_hartree") is None or not evidence.get(
            "oniom_layers_complete"
        ):
            blockers.append("oniom_layer_or_extrapolated_energy_missing")
    elif kind == "open_shell":
        spin = parsed.get("spin_diagnostics") or {}
        label = evidence.get("multiplicity")
        multiplicity = state_integer(label, "multiplicity") if label is not None else None
        if not multiplicity or multiplicity < 2 or not isinstance(spin, dict) or spin.get("available") is not True:
            blockers.append("open_shell_multiplicity_or_spin_missing")
        else:
            expected = (multiplicity - 1) * (multiplicity + 1) / 4
            tolerance = arguments.get("spin_tolerance")
            if tolerance is None:
                blockers.append("spin_tolerance_required")
            elif type(tolerance) not in (int, float) or not 0 <= tolerance <= sys.float_info.max:
                blockers.append("spin_tolerance_invalid")
            elif any(
                not _spin_matches(spin.get(key), expected, tolerance)
                for key in ("s2_before", "s2_after")
            ):
                blockers.append("spin_contamination_exceeds_tolerance")
    return blockers
