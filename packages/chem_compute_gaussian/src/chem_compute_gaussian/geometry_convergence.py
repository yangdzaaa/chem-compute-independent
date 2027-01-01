"""Printed optimizer criteria, without replacing Gaussian's convergence rules."""

from __future__ import annotations

import math
import re
from typing import Any

from chem_compute_gaussian.log_metadata import finite_number

_HEADER = re.compile(r"^\s*Item\s+Value\s+Threshold\s+Converged\?\s*$", re.I | re.M)
_ROW = re.compile(
    r"^\s*(Maximum\s+Force|RMS\s+Force|Maximum\s+Displacement|RMS\s+Displacement)\s+(.*)$", re.I
)
_FIELDS = {"maximum_force", "rms_force", "maximum_displacement", "rms_displacement"}
_CARTESIAN = re.compile(r"^\s*Cartesian Forces:\s+Max\s+(\S+)\s+RMS\s+(\S+)\s*$", re.I)


def check_final_optimization_step(segment: str) -> None:
    """An earlier cycle's table cannot stand in for a damaged final Opt step."""
    before = segment.partition("Optimization completed.")[0]
    # Compact reports with neither diagnostic still use the existing explicit
    # completion and stationarity checks. Do not reinterpret Gaussian's YES/NO.
    if not re.search(r"(?im)^[ \t]*Step number\b", before) and not _HEADER.search(before):
        return
    final = before.rpartition("SCF Done:")[2]
    step = re.search(r"(?im)^[ \t]*Step number[ \t]+[1-9]\d*\b", final)
    if not step:
        raise ValueError("gaussian_optimization_step_number_missing")
    scanner = GaussianGeometryScanner()
    scanner.consume(final[step.end():])
    table = scanner.result()["latest"]
    if not table:
        raise ValueError("gaussian_optimization_convergence_table_missing")
    if table["status"] in {"invalid", "incomplete"}:
        raise ValueError("gaussian_optimization_convergence_table_incomplete")


def review_saddle_forces(segment: str) -> None:
    """Flag discordant Cartesian residuals without rewriting the optimizer verdict."""
    if "Cartesian Forces:" not in segment:
        return
    scanner = GaussianGeometryScanner()
    scanner.consume(segment)
    table = scanner.result()["latest"]
    if not table or table["status"] != "all_reported_yes" or "cartesian_forces" not in table:
        return
    cartesian = table["cartesian_forces"]
    if all(cartesian[key] > table["rows"][key]["threshold"] for key in ("maximum_force", "rms_force")):
        raise ValueError("gaussian_saddle_cartesian_force_review")


class GaussianGeometryScanner:
    """Read complete lines, retaining the latest 128 tables of this segment."""

    def __init__(self, *, start_line: int = 1) -> None:
        self.line_number = start_line - 1
        self.table_count = 0
        self.tables: list[dict[str, Any]] = []
        self._cartesian: dict[str, Any] | None = None
        self._open = False

    def consume(self, text: str) -> None:
        for line in text.splitlines():
            self.line_number += 1
            if "Cartesian Forces:" in line:
                self._cartesian = None
                if match := _CARTESIAN.match(line):
                    try:
                        maximum, rms = map(finite_number, match.groups())
                    except ValueError:
                        continue
                    if maximum >= rms >= 0:
                        self._cartesian = dict(
                            maximum_force=maximum, rms_force=rms, unit="hartree/bohr", line=self.line_number,
                        )
                continue
            if _HEADER.match(line):
                self.tables.append(
                    {
                        "table_index": self.table_count,
                        "start_line": self.line_number,
                        "rows": {},
                        "issues": [],
                    }
                )
                if self._cartesian is not None:
                    self.tables[-1]["cartesian_forces"] = self._cartesian
                    self._cartesian = None
                self.table_count += 1
                self.tables = self.tables[-128:]
                self._open = True
                continue
            if not self._open:
                continue
            match = _ROW.match(line)
            if not match:
                if line.strip():
                    self._open = False
                continue
            table = self.tables[-1]
            key = "_".join(match[1].lower().split())
            tokens = match[2].split()
            row: dict[str, Any] = {
                "value": None,
                "threshold": None,
                "reported_converged": None,
                "ratio": None,
                "line": self.line_number,
            }
            try:
                if len(tokens) != 3 or tokens[2].upper() not in {"YES", "NO"}:
                    raise ValueError("invalid_row")
                value, threshold = finite_number(tokens[0]), finite_number(tokens[1])
                if value < 0 or threshold <= 0 or not math.isfinite(value / threshold):
                    raise ValueError("invalid_value_or_threshold")
                row.update(
                    value=value,
                    threshold=threshold,
                    reported_converged=tokens[2].upper() == "YES",
                    ratio=value / threshold,
                )
            except ValueError:
                issue = f"invalid:{key}"
                if issue not in table["issues"]:
                    table["issues"].append(issue)
            if key in table["rows"]:
                issue = f"duplicate:{key}"
                if issue not in table["issues"]:
                    table["issues"].append(issue)
                row.update(value=None, threshold=None, reported_converged=None, ratio=None)
            table["rows"][key] = row

    def result(self) -> dict[str, Any]:
        tables = []
        for source in self.tables:
            rows = {key: dict(value) for key, value in source["rows"].items()}
            status = (
                "invalid"
                if source["issues"]
                else "incomplete"
                if set(rows) != _FIELDS
                else "all_reported_yes"
                if all(row["reported_converged"] for row in rows.values())
                else "some_reported_no"
            )
            tables.append(
                {**source, "rows": rows, "issues": list(source["issues"]), "status": status}
            )
        return {
            "schema_version": "chem.compute.gaussian.geometry-convergence.v1",
            "table_count": self.table_count,
            "latest": tables[-1] if tables else None,
            "tables": tables,
            "history_truncated": self.table_count > len(tables),
            "value_basis": "printed_optimizer_coordinates",
            "qualification": "observations_only",
        }
