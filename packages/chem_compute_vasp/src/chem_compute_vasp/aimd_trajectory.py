"""Common AIMD trajectory observations for standalone and collected project runs."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from io import BytesIO, TextIOWrapper
from pathlib import Path
from typing import Any, TextIO

from chem_compute_core.runtime_support import JsonDict

from chem_compute_vasp.calculation_analysis import incar_values
from chem_compute_vasp.diagnostic_trends import analyze_md_temperature
from chem_compute_vasp.input_validation import int_or_none, last_finite_record_float
from chem_compute_vasp.text_output import collect_ionic_settings, stream_outcar_summary


@dataclass(frozen=True)
class XdatcarCoverage:
    count: int = 0
    complete: bool = False
    starts_at_one_and_sequential: bool = False
    first_marker: int | None = None
    uniform_marker_stride: int | None = None


def parse_poscar_counts(line: str) -> list[int] | None:
    fields = line.split()
    if not fields or any(not re.fullmatch(r"\d+", field) for field in fields):
        return None
    counts = [int(field) for field in fields]
    return counts if sum(counts) > 0 else None


def _number(value: str | None) -> float | None:
    try:
        parsed = float((value or "").split()[0].replace("D", "E").replace("d", "e"))
    except (ValueError, IndexError):
        return None
    return parsed if math.isfinite(parsed) else None


def parse_aimd_result(workdir: Path, *, window: int | None = None, summary: JsonDict | None = None) -> JsonDict:
    xdatcar = workdir / "XDATCAR"
    oszicar = workdir / "OSZICAR"
    outcar = workdir / "OUTCAR"
    input_path = workdir / "INCAR"
    incar = incar_values(input_path.read_text()) if input_path.is_file() else {}
    frame_evidence = XdatcarCoverage()
    steps = []
    reference = None
    if (workdir / "POSCAR").is_file():
        with (workdir / "POSCAR").open(errors="replace") as stream:
            stream.readline()
            reference = _trajectory_header(stream)
    if xdatcar.is_file():
        with xdatcar.open(errors="replace") as stream:
            frame_evidence = _trajectory_frames(stream, reference)
    if oszicar.is_file():
        with oszicar.open(errors="replace") as stream:
            steps = _oszicar_steps(stream)
    if summary is None and outcar.is_file():
        if window or len(steps) != int_or_none(incar.get("NSW")):
            summary = stream_outcar_summary(outcar)
        else:
            # Read the effective time base without scanning an entire long MD log.
            settings: JsonDict = {}
            with outcar.open(errors="replace") as stream:
                for line in stream.readlines(512 * 1024):
                    collect_ionic_settings(line, settings)
                    if "time-step for ionic-motion" in line:
                        break
            summary = {"ionic_settings": settings}
    return _review(workdir, incar, frame_evidence, steps, window, summary)


def analyze_collected_aimd(workdir: Path, incar: dict[str, Any], contents: dict[str, bytes],
                           outcar: JsonDict) -> JsonDict:
    """Use only sealed inputs and output bytes verified by the project runtime."""
    with (TextIOWrapper(BytesIO(contents.get("XDATCAR", b"")), errors="replace") as trajectory,
          TextIOWrapper(BytesIO(contents.get("OSZICAR", b"")), errors="replace") as energies):
        tags = {name: str(value) for name, value in incar.items()}
        nsw = int_or_none(tags.get("NSW"))
        with TextIOWrapper(BytesIO(contents.get("POSCAR", b"")), errors="replace") as structure:
            structure.readline()
            reference = _trajectory_header(structure)
        return _review(workdir, tags, _trajectory_frames(trajectory, reference), _oszicar_steps(energies),
                       nsw if nsw and nsw > 0 else None, outcar)


def aimd_method_tags(tags: dict[str, str], trajectory: JsonDict) -> dict[str, str]:
    """Compare method readback to the verified schedule, retaining the original request."""
    if trajectory.get("status") == "ok" and "effective_nsw_differs_from_request" in trajectory["warnings"]:
        return {**tags, "NSW": str(trajectory["effective_nsw"])}
    return tags


def _review(workdir: Path, incar: dict[str, str], frame_evidence: XdatcarCoverage,
            md_steps: list[JsonDict], window: int | None, outcar: JsonDict | None) -> JsonDict:
    xdat_steps = frame_evidence.count
    temperatures = [step["temperature"] for step in md_steps if step.get("temperature") is not None]
    energies = [step["energy"] for step in md_steps if step.get("energy") is not None]
    blockers = []
    if not md_steps or any(step["step"] != i for i, step in enumerate(md_steps, 1)):
        blockers.append("md_step_discontinuity")
    if len(temperatures) != len(md_steps) or len(energies) != len(md_steps):
        blockers.append("md_temperature_or_energy_missing")
    requested = int_or_none(incar.get("NSW"))
    settings = (outcar or {}).get("ionic_settings") or {}
    effective = settings.get("NSW", requested)
    stride = int_or_none(incar.get("NBLOCK", "1"))
    warnings = []
    if effective != requested:
        # VASP 6.2.1 can reduce NSW to the last complete NBLOCK * KBLOCK.
        # Never infer this from the number of records or an echoed INCAR alone.
        block = settings.get("NBLOCK", 0) * settings.get("KBLOCK", 0)
        if (outcar and outcar.get("completed") and requested and block > 0
                and settings.get("requested_nsw") == requested
                and settings.get("IBRION") == 0 and settings.get("NBLOCK") == stride
                and effective == requested // block * block and effective > 0):
            warnings.append("effective_nsw_differs_from_request")
        else:
            blockers.append("md_effective_step_count_conflict")
    if len(md_steps) != effective:
        blockers.append("md_step_count_unverified")
    if (outcar or {}).get("run_header_count", 0) > 1:
        blockers.append("aimd_multiple_outcar_runs")
    if (settings.get("requested_nsw", requested) != requested
            or settings.get("NBLOCK", stride) != stride or settings.get("IBRION", 0) != 0):
        blockers.append("aimd_execution_settings_conflict")
    trajectory_broken = (not frame_evidence.complete or not stride or stride < 1
                         or xdat_steps != len(md_steps) // stride)
    if trajectory_broken:
        blockers.append("incomplete_trajectory")
    dt = _number(incar.get("POTIM"))
    if dt and "POTIM" in settings:
        observed_dt = _number(settings["POTIM"])
        if observed_dt is None or not math.isclose(observed_dt, dt, abs_tol=0.00005):
            blockers.append("aimd_timestep_conflict")
    valid_md = dt is not None and dt > 0 and int_or_none(incar.get("IBRION")) == 0
    if not valid_md:
        blockers.append("aimd_requires_ibrion_zero_and_positive_timestep")
    segments = {}
    handoff = {}
    if not trajectory_broken and not blockers and dt is not None and dt > 0 and stride:
        scale = None
        if frame_evidence.starts_at_one_and_sequential:
            scale = stride
        elif (frame_evidence.first_marker == stride and
              frame_evidence.uniform_marker_stride in {None, stride}):
            scale = 1
        if scale is None:
            blockers.append("xdatcar_configurations_cannot_be_bound_to_ionic_steps")
        else:
            handoff = {
                "format": "vasp_xdatcar", "first_native_step": stride,
                "step_interval": stride, "timestep_fs": dt, "xdatcar_step_scale": scale,
                "expected_last_step": xdat_steps * stride,
            }
    continuous = "md_step_discontinuity" not in blockers
    if window and valid_md:
        segments = dict(
            timestep_fs=dt, segments=_drift_segments(md_steps, dt / 1000, window),
            conditions={k: incar.get(k) for k in ("MDALGO", "SMASS", "TEBEG", "TEEND", "NBLOCK")},
            scope="OSZICAR.E trend only; thermostat work and equilibration not verified",
        )
    if valid_md and outcar is not None and "aimd_temperature_history" in outcar:
        history = outcar["aimd_temperature_history"]
        cross = dict(status="unavailable", observations=len(history), tolerance_k=0.1)
        if history and len(history) == len(temperatures) == len(md_steps):
            peak, consistent = 0.0, True
            for row, step in zip(history, md_steps, strict=True):
                # VASP 6 can round to whole K in OSZICAR and 0.01 K in
                # OUTCAR. Apply that allowance only to the affected row.
                tolerance = 0.505 if step.get("whole_kelvin") else 0.1
                delta = abs(row["temperature_k"] - step["temperature"])
                peak = max(peak, delta)
                consistent &= delta <= tolerance + 1e-12
                cross["tolerance_k"] = max(cross["tolerance_k"], tolerance)
            cross.update(max_difference_k=peak, status="consistent" if consistent else "conflict")
            if not consistent:
                blockers.append("temperature_source_conflict")
        elif history:
            blockers.append("temperature_history_length_mismatch")
        segments["temperature_crosscheck"] = cross
    return {
        **segments,
        **({"trajectory_segment_parameters": handoff} if handoff and not blockers else {}),
        "status": "partial" if blockers else "ok",
        "blockers": blockers,
        "warnings": warnings,
        "requested_nsw": requested,
        "effective_nsw": effective,
        "nsw_source": "OUTCAR" if "NSW" in settings else "INCAR",
        "ensemble_equilibration_verified": False,
        "energy_kind": "OSZICAR.E_eV",
        "workdir": str(workdir),
        "xdatcar_steps": xdat_steps,
        "oszicar_steps": len(md_steps),
        "temperature_first": temperatures[0] if temperatures else None,
        "temperature_last": temperatures[-1] if temperatures else None,
        "temperature_drift": temperatures[-1] - temperatures[0]
        if continuous and len(temperatures) == len(md_steps) >= 2 else None,
        "temperature_trend": analyze_md_temperature(
            temperatures,
            tebeg=_number(incar.get("TEBEG")),
        ),
        "energy_first": energies[0] if energies else None,
        "energy_last": energies[-1] if energies else None,
        "energy_drift": energies[-1] - energies[0]
        if continuous and len(energies) == len(md_steps) >= 2 else None,
        "trajectory_broken": trajectory_broken,
    }


def _drift_segments(steps: list[JsonDict], dt: float, window: int) -> list[JsonDict]:
    from statistics import linear_regression, stdev

    rows = []
    start = 0
    for end in range(1, len(steps) + 1):
        if (end < len(steps) and end - start < window
                and steps[end]["step"] == steps[end - 1]["step"] + 1):
            continue
        group = steps[start:end]
        row = dict(first_record=start + 1, last_record=end, first_step=group[0]["step"],
                   last_step=group[-1]["step"], sample_span_ps=(len(group) - 1) * dt,
                   samples=len(group), blockers=[])
        if len(group) < 2:
            row["blockers"].append("insufficient_samples")
        else:
            times = [i * dt for i in range(len(group))]
            for key, unit in (("temperature", "k"), ("energy", "ev"), ("magnetization", "mu_b")):
                values = [step[key] for step in group]
                if key == "magnetization" and all(v is None for v in values):
                    continue
                if None in values:
                    row["blockers"].append(key + "_missing")
                    continue
                slope, intercept = linear_regression(times, values)
                residuals = [v - intercept - slope*t for t, v in zip(times, values, strict=True)]
                row[f"{key}_slope_{unit}_ps"] = slope
                row[f"{key}_rmse_{unit}"] = math.sqrt(sum(x*x for x in residuals) / len(group))
                row[f"{key}_mean_{unit}"] = sum(values) / len(group)
                row[f"{key}_sample_sd_{unit}"] = stdev(values)
        rows.append(row)
        start = end
    return rows


def _trajectory_header(handle: TextIO) -> tuple[tuple[str, ...], list[int]] | None:
    try:
        scale = [float(v) for v in handle.readline().split()]
        cell = [[float(v) for v in handle.readline().split()] for _ in range(3)]
    except ValueError:
        return None
    if not (len(scale) == 1 or (len(scale) == 3 and min(scale) > 0)):
        return None
    if not all(math.isfinite(v) and v for v in scale) or any(
        len(row) != 3 or not all(map(math.isfinite, row)) for row in cell
    ):
        return None
    from numpy.linalg import matrix_rank

    if matrix_rank(cell) < 3:
        return None
    species = handle.readline()
    if counts := parse_poscar_counts(species):
        return (), counts
    counts = parse_poscar_counts(handle.readline())
    names = tuple(species.split())
    return (names, counts) if counts and len(names) == len(counts) else None


def _trajectory_frames(handle: TextIO, reference: tuple[tuple[str, ...], list[int]] | None = None) -> XdatcarCoverage:
    handle.readline()  # comment
    header = _trajectory_header(handle)
    if not header:
        return XdatcarCoverage()
    if reference and (reference[1] != header[1] or (reference[0] and header[0] and reference[0] != header[0])):
        return XdatcarCoverage()
    atoms = sum(header[1])
    count = 0
    last_configuration = 0
    first_configuration = None
    interval = None
    regular = True
    marker = re.compile(r"\s*Direct\s+configuration\s*=\s*(\d+)\s*", re.I)
    for line in handle:
        if not line.strip():
            continue
        match = marker.fullmatch(line)
        if not match:
            # Variable-cell trajectories may repeat the header before each
            # frame. Arbitrary lines or a partial next header are not EOF.
            if not count or _trajectory_header(handle) != header:
                return XdatcarCoverage(count=count)
            match = marker.fullmatch(handle.readline())
            if not match:
                return XdatcarCoverage(count=count)
        configuration = int(match[1])
        if configuration <= last_configuration:
            return XdatcarCoverage(count=count)
        if count == 0:
            first_configuration = configuration
        elif count == 1:
            interval = configuration - last_configuration
        else:
            regular &= configuration - last_configuration == interval
        last_configuration = configuration
        for _ in range(atoms):
            tokens = handle.readline().split()
            try:
                if len(tokens) != 3 or not all(math.isfinite(float(x)) for x in tokens):
                    return XdatcarCoverage(count=count)
            except ValueError:
                return XdatcarCoverage(count=count)
        count += 1
    return XdatcarCoverage(
        count=count, complete=count > 0, first_marker=first_configuration,
        starts_at_one_and_sequential=first_configuration == 1 and regular and interval in {1, None},
        uniform_marker_stride=interval if regular else 0,
    )


def _oszicar_steps(stream: TextIO) -> list[JsonDict]:
    steps = []
    for line in stream:
        if not re.search(r"\bT\s*=", line):
            continue
        step_match = re.match(r"\s*(\d+)", line)
        if step_match:
            steps.append({
                "step": int(step_match.group(1)),
                "temperature": last_finite_record_float(line, r"\bT\s*="),
                "whole_kelvin": bool(re.search(r"\bT\s*=\s*\d+\.(?=\s|$)", line)),
                "energy": last_finite_record_float(line, r"\bE\s*="),
                "magnetization": last_finite_record_float(line, r"\bmag\s*=")
                if re.search(r"\bmag\s*=\s*\S+\s*$", line, re.I) else None,
            })
    return steps


def parse_oszicar_md(path: Path) -> list[JsonDict]:
    with path.open(errors="replace") as stream:
        return _oszicar_steps(stream)


def parse_xdatcar_steps(path: Path) -> int:
    with path.open(errors="replace") as stream:
        return sum(1 for line in stream if re.search(r"Direct configuration=", line, flags=re.I))
