"""Read a bounded band snapshot. This module also runs on stdlib-only remote hosts."""
import json
import math
import os
import re
import stat
import sys
from collections.abc import Iterator

_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?"
_FORCE = re.compile(r"^[ \t]*POSITION\s+TOTAL-FORCE\b", re.M)
_ITER = re.compile(r"\bIteration\s+(\d+)\s*\(\s*(\d+)\s*\)")


def _number(value: "str | float", *, oszicar: "float | None" = None) -> float:
    """Check that a number is finite and agrees with any paired OSZICAR record."""
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("nonfinite_neb_value")
    if oszicar is not None:
        # Half a unit at eight significant digits, plus OUTCAR's eight decimal
        # places. Never loosen the tolerance based on an edited token.
        quantum = 10.0 ** (math.floor(math.log10(abs(result))) - 7) if result else 0.0
        if not math.isclose(result, oszicar, rel_tol=0, abs_tol=0.5 * quantum + 5.1e-9):
            raise ValueError("oszicar_energy_mismatch")
    return result


def oszicar_matches(reference: float, printed: float) -> bool:
    try:
        _number(reference, oszicar=printed)
    except ValueError:
        return False
    return True


def ionic_footer(line: str) -> "tuple[int, float | None, float | None] | None":
    """A torn F/E0 footer supersedes earlier steps, unlike a pending DAV line."""
    start = re.match(r"\s*(\d+)\s+F\s*(?:=|$)", line)
    if not start:
        return None
    step = int(start[1])
    values = re.match(r"\s*("+_NUMBER+r")\s+E0\s*=\s*("+_NUMBER+r")(?=\s|$)", line[start.end():])
    if step > 0 and values and not re.search(r"\b(?:E0|F)\s*=", line[start.end()+values.end():]):
        energy, e0 = float(values[1]), float(values[2])
        if math.isfinite(energy) and math.isfinite(e0):
            return step, energy, e0
    return step, None, None


def frame_energy(text: str) -> "tuple[float | None, bool, float | None]":
    """Return F, presence of a sigma-zero record, and E0 for the same force table."""
    free = sigma = None
    totals = re.findall(r"(?im)^[ \t]*(?:free[ \t]+energy[ \t]+)?TOTEN\b([^\r\n]*)", text)
    if len(totals) == 1:
        value = re.fullmatch(r"\s*=\s*("+_NUMBER+r")\s+eV\s*", totals[0])
        if value and math.isfinite(float(value[1])):
            free = float(value[1])
    records = re.findall(r"energy\(sigma->0\)[ \t]*=[ \t]*([^\r\n]*)", text)
    if len(records) == 1 and re.fullmatch(_NUMBER, records[0].strip()) and math.isfinite(float(records[0])):
        sigma = float(records[0])
    return free, bool(records), sigma


def optimizer_summary(text: str) -> "tuple[int, float] | None":
    """The maximum and RMS must come from one unambiguous post-projection row."""
    rows = list(re.finditer(r"(?m)^[ \t]*FORCES:[ \t]*max atom\b[^\r\n]*", text))
    if len(rows) != 1 or rows[0].end() == len(text) or "NEB:" not in text[:rows[0].start()]:
        return None
    match = re.fullmatch(r"\s*FORCES:\s*max atom,\s*RMS\s*=?\s+("+_NUMBER+r")\s+("+_NUMBER+r")\s*", rows[0][0])
    if match and all(0 <= float(value) < math.inf for value in match.groups()):
        return rows[0].end(), float(match[1])
    return None


def tangent_projection(text: str) -> "tuple[float, float] | None":
    """Signed spring and real projections, not the perpendicular force norm."""
    rows = re.findall(r"(?im)^[ \t]*NEB:\s*projections on to tangent\b([^\r\n]*)", text)
    if len(rows) != 1:
        return None
    match = re.fullmatch(rf"\s*\(spring,\s*REAL\)\s+({_NUMBER})\s+({_NUMBER})\s*", rows[0])
    if not match or not all(math.isfinite(float(v)) for v in match.groups()):
        return None
    return float(match[1]), float(match[2])


def _table(text, width, count=None):
    rows = []
    for line in text.splitlines():
        if not line.strip() or set(line.strip()) == {"-"}:
            if rows:
                break
            continue
        fields = line.split()
        if len(fields) != width:
            break
        values = tuple(float(x) for x in fields)
        if not all(math.isfinite(x) for x in values):
            raise ValueError("nonfinite_force_table")
        rows.append(values[-3:])
    if count is not None and len(rows) != count:
        raise ValueError(f"incomplete_force_table:{width}:{len(rows)}/{count}")
    return rows


def _moment_totals(block: str) -> "list[float] | None":
    """Read the last collinear projection in this iteration only."""
    headers = list(re.finditer(r"^[ \t]*magnetization\s*\(([xyz])\)[ \t]*$", block, re.M))
    if not headers or any(h[1] != "x" for h in headers):
        return None
    lines = iter(line.split() for line in block[headers[-1].end():].splitlines() if line.strip())
    columns: list[str] = next(lines, [])
    if columns[:3] != ["#", "of", "ion"] or columns[-1] != "tot" or set("".join(next(lines, []))) != {"-"}:
        return None
    values: list[float] = []
    width = len(columns)-2
    try:
        for fields in lines:
            if set("".join(fields)) == {"-"}:
                footer: list[str] = next(lines, [])
                if footer[:1] != ["tot"]:
                    return values if len(values) == 1 else None
                if len(footer) != width:
                    return None
                for field in footer[1:]:
                    _number(field)
                return values or None
            if len(fields) != width or fields[0] != str(len(values)+1):
                return None
            values.append([_number(field) for field in fields[1:]][-1])
    except ValueError:
        return None
    return None


def current_neb_run(text: str, *, headers: "list[int] | None" = None) -> str:
    """An appended restart may repeat an ionic step and its energy."""
    start = previous = electronic = 0
    for header in re.finditer(r"(?im)^[ \t]*vasp\.\d", text):
        start = header.start()
        if headers is not None:
            headers.append(start)
    for marker in _ITER.finditer(text, start):
        step, scf = int(marker[1]), int(marker[2])
        if step < previous or (step == previous and (scf == 1 or scf < electronic)):
            start = marker.start()
        previous, electronic = step, scf
    return text[start:]


def _frames(
    text: str,
    history: "dict[int, dict[str, float | None]]",
    moments: "dict[str, list[float] | None] | None" = None,
    timings: "dict[str, str] | None" = None,
    *,
    current_run: "str | None" = None,
    electronic_markers: "list[str] | None" = None,
    frame_checks: "dict | None" = None,
) -> "Iterator[str]":
    """Keep positions and tangents together, before the next SCF iteration."""
    text = current_neb_run(text) if current_run is None else current_run
    starts = list(_FORCE.finditer(text))
    iterations = list(_ITER.finditer(text))
    candidates: dict[int, tuple[int, int, int] | None] = {}
    latest = max(history, default=0)
    for index in reversed(range(len(starts))):
        start = starts[index].start()
        stop = starts[index + 1].start() if index + 1 < len(starts) else len(text)
        following = _ITER.search(text, start, stop)
        while iterations and iterations[-1].start() >= start:
            iterations.pop()
        step = int(iterations[-1][1]) if iterations else None
        if step is None or step not in history:
            if step and history and step > latest:
                # An unfinished next SCF is harmless. An already evaluated
                # newer ionic table makes the last OSZICAR footer stale.
                newer = text[start:following.start() if following else stop]
                if "TOTEN" in newer or "FORCES: max atom" in newer:
                    return
            continue
        # A second table (even a torn one) makes this step ambiguous.
        # Validate before yielding so a malformed duplicate cannot be ignored.
        if step in candidates or (following and int(following[1]) == step):
            candidates[step] = None
        else:
            candidates[step] = (iterations[-1].start(), start, following.start() if following else stop)
    for step, bounds in candidates.items():
        if bounds is None:
            continue
        iteration, start, stop = bounds
        block = text[start:stop]
        summary = optimizer_summary(block)
        if summary is None:
            continue
        end, value = summary
        total, has_sigma, sigma = frame_energy(block)
        if total is None or (has_sigma and sigma is None):
            continue
        # The snapshot reader ships _number and frame_energy with this loop.
        try:
            _number(total, oszicar=history[step]["energy_ev"])
            if sigma is not None:
                _number(sigma, oszicar=history[step]["energy_sigma0_ev"])
        except ValueError:
            continue
        history[step]["optimizer_max_ev_per_ang"] = value
        if moments is not None:
            moments[str(step)] = _moment_totals(text[iteration:stop])
        if timings is not None:
            lines = re.findall(r"(?im)^[ \t]*LOOP\+:[^\r\n]*(?=\r?\n)", block[end:])
            if len(lines) == 1 and len(lines[0]) <= 256:
                timings[str(step)] = lines[0]
        if frame_checks is not None:
            try:
                count = len(_table(block.partition("\n")[2], 6))
            except ValueError:
                count = None
            frame_checks[str(step)] = dict(rows=count, tangent_reported=tangent_projection(block) is not None,
                                           markers=[])
        markers = electronic_markers if step == latest else []
        if markers is not None and (frame_checks is not None or step == latest):
            # Bind marker lines to the last electronic iteration of this step only.
            for line in text[iteration:stop].splitlines():
                if "EDIFF" in line or "NELM" in line or "self-consistency" in line:
                    if len(line) > 512 or len(markers) >= 16:
                        markers.clear()
                        if step == latest:
                            raise ValueError("neb_electronic_marker_window_invalid")
                        frame_checks[str(step)]["rows"] = None
                        break
                    markers.append(line)
            if frame_checks is not None:
                frame_checks[str(step)]["markers"] = markers
        if step == latest:
            yield block[:end]


def ionic_history(
    osz: str, history_steps: int, *, reject_restarts: bool = False
) -> "dict[int, dict[str, float | None]]":
    history: dict[int, dict[str, float | None]] = {}
    for line in osz.splitlines(keepends=True):
        item = ionic_footer(line)
        if item:
            step, energy, sigma0 = item
            if energy is None or not line.endswith("\n"):
                history.clear()
                continue
            mag = re.search(r"\bmag=\s*("+_NUMBER+r")\s*$", line)
            if history and step != next(reversed(history))+1:
                if reject_restarts and step <= next(reversed(history)):
                    raise ValueError("neb_oszicar_multiple_runs")
                history.clear()
            history[step] = dict(step=step, energy_ev=energy, energy_sigma0_ev=sigma0,
                                 magnetization_mu_b=_number(mag[1]) if mag else None)
            if len(history) > history_steps:
                del history[next(iter(history))]
    return history


def image_count(value: object) -> int:
    """Bound the number of intermediate images supported by the indexed reader."""
    token = str(value).strip()
    if not re.fullmatch(r"[0-9]{1,2}", token) or not 1 <= int(token) <= 32:
        raise ValueError("neb_images_invalid")
    return int(token)


def image_declaration(incar: str) -> "str | None":
    """Distinguish an absent IMAGES tag from conflicting or malformed declarations."""
    entries = re.sub(r"[#!][^\n]*", "", incar).replace(";", "\n")
    counts = re.findall(r"^[ \t]*IMAGES[ \t]*=([^\n]*)", entries, re.I | re.M)
    if not counts:
        return None
    if len(counts) != 1:
        raise ValueError("neb_images_invalid")
    return counts[0].strip()


def declared_image_count(incar: str) -> "int | None":
    count = image_declaration(incar)
    return image_count(count) if count is not None else None


def image_role(image_id: str, final_index: "int | None") -> str:
    if int(image_id) == 0:
        return "initial"
    return "final" if int(image_id) == final_index else "internal"


def outcar_run(text: str) -> "tuple[str, str]":
    """Classify a native terminal envelope; a small tail alone cannot prove closure."""
    headers: list[int] = []
    run = current_neb_run(text, headers=headers)
    if len(headers) > 1 or (headers and len(run) != len(text) - headers[0]):
        return "multiple_runs", run
    if not headers:
        return "unverified", run
    if _ITER.search(text, 0, headers[0]):
        # Standalone force excerpts may concatenate partial blocks. The
        # latest block remains diagnostic, but cannot prove run closure.
        if re.search(r"(?im)^[ \t]*(?:executed on |General timing and accounting)", text):
            return "multiple_runs", run
        return "unverified", run
    tail = text.rpartition("Iteration")[2]
    if (len(re.findall(r"(?im)^[ \t]*General timing and accounting\b", text)) == 1
            and re.search(r"(?im)^[ \t]*General timing and accounting\b", tail)
            and re.search(r"(?im)^[ \t]*Voluntary context switches:\s*\d+[ \t]*\r?\n\s*\Z", tail)):
        return "closed", run
    return "incomplete", run


def _restart_positions(text, latest):
    """Validate an available terminal OUTCAR without requiring NEB convergence."""
    state, run = outcar_run(text)
    if state == "multiple_runs":
        raise ValueError("neb_outcar_multiple_runs")
    iterations = list(_ITER.finditer(run))
    terminal = re.search(r"(?im)^\s*General timing and accounting", run)
    if re.search(r"(?im)^[ \t]*executed on\s+", run) and (
        not terminal or not re.search(r"(?im)^[ \t]*Voluntary context switches:\s*\d+[ \t]*\r?\n\s*\Z", run)
    ):
        raise ValueError("neb_restart_terminal_incomplete")
    if not iterations:
        if terminal or run != text or re.search(r"(?im)^\s*vasp\.\d", run):
            raise ValueError("neb_restart_iteration_missing")
        return None
    step = int(iterations[-1][1])
    if step < latest["step"] or (terminal and step != latest["step"]):
        raise ValueError("neb_restart_outcar_step_mismatch")
    if not terminal:
        return None
    cycle = run[iterations[-1].end():terminal.start()]
    tables = list(_FORCE.finditer(cycle))
    if len(tables) != 1:
        raise ValueError("neb_restart_force_frame_missing")
    frame = cycle[tables[0].end():]
    total, has_sigma, sigma = frame_energy(frame)
    if (total is None or not oszicar_matches(total, latest["energy_ev"])
            or (has_sigma and (sigma is None or not oszicar_matches(sigma, latest["energy_sigma0_ev"])))):
        raise ValueError("neb_restart_energy_mismatch")
    positions = []
    for line in frame.splitlines()[1:]:
        if line.strip().lower().startswith("total drift") and positions:
            return positions
        if line.strip().strip("-"):
            fields = line.split()
            if len(fields) != 6:
                break
            positions.append([_number(v) for v in fields[:3]])
    raise ValueError("neb_restart_force_frame_missing")


def read_band(root, restart=False, history_steps=3, inherit_settings=False, *, staging=False, allow_missing_images=False):
    root = os.path.abspath(root)
    if os.path.realpath(root) != root:
        raise ValueError("neb_source_symlink")
    stamps = {}
    current_file = ""

    def read(name, limit=1024*1024, tail=False):
        nonlocal current_file
        current_file = name
        path = os.path.join(root, name)
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            info = os.fstat(fd)
            size = info.st_size
            if not stat.S_ISREG(info.st_mode) or not size or (not tail and size > limit):
                raise ValueError("neb_source_invalid:"+name)
            stamps[path] = (info.st_dev, info.st_ino, size, info.st_mtime_ns)
            length = min(size, limit)
            data = os.pread(fd, length, size-length)
            if len(data) != length:
                raise ValueError("neb_source_short_read:"+name)
            if length < size:
                data = data.partition(b"\n")[2]
            return data.decode("utf-8")
        finally:
            os.close(fd)

    incar = read("INCAR", 65536)
    count = declared_image_count(incar)
    if count is None:
        raise ValueError("neb_images_invalid")
    ids = [f"{i:02d}" for i in range(count+2)]
    found = {name for name in os.listdir(root) if name.isdigit()}
    expected = set(ids)
    # Only a local, read-only collection may retain placeholders. A stray
    # image makes the intended sequence ambiguous, even in that mode.
    if found != expected and not (
        allow_missing_images and not restart and not staging and found < expected
    ):
        raise ValueError("neb_image_sequence_invalid")
    result = {"incar": incar, "images": {}}
    if inherit_settings:
        result["kpoints"] = read("KPOINTS", 65536)
    for image in ids:
        folder = os.path.join(root, image)
        if image not in found:
            result["images"][image] = {"error": "neb_image_directory_missing:"+image}
            continue
        if os.path.islink(folder) or not os.path.isdir(folder):
            raise ValueError("neb_image_directory_invalid:"+image)
        row = result["images"][image] = {}
        try:
            if not (restart and staging) or image in (ids[0], ids[-1]):
                row["poscar"] = read(image+"/POSCAR")
            if image in (ids[0], ids[-1]):
                continue
            osz = read(image+"/OSZICAR", tail=True)
            history = ionic_history(osz, history_steps, reject_restarts=True)
            if not history:
                raise ValueError("neb_ionic_summary_missing:"+image)
            # OSZICAR remains useful for diagnosis even if the OUTCAR read fails.
            row["history"] = [history[k] for k in sorted(history)]
            pending = False
            for line in reversed(osz.splitlines()):
                if ionic_footer(line):
                    break
                if re.match(r"\s*[A-Za-z][\w-]*\s*:\s*\d", line):
                    pending = True
                    break
            if restart:
                if pending:
                    raise ValueError("neb_restart_newer_electronic_cycle_pending")
                row["contcar"] = read(image+"/CONTCAR")
                if os.path.lexists(os.path.join(folder, "OUTCAR")):
                    out = read(image+"/OUTCAR", 8*1024*1024, tail=True)
                    row["terminal_positions"] = _restart_positions(out, history[max(history)])
            else:
                out = read(image+"/OUTCAR", 8*1024*1024, tail=True)
                row["outcar_run"], run = outcar_run(out)
                if row["outcar_run"] == "multiple_runs":
                    row["error"] = "neb_outcar_multiple_runs"
                    continue
                row["moments"] = {}
                row["timings"] = {}
                row["electronic_markers"] = []
                row["frame_checks"] = {}
                frames = list(_frames(out, history, row["moments"], row["timings"], current_run=run,
                                      electronic_markers=row["electronic_markers"], frame_checks=row["frame_checks"]))
                if len(frames) == 1 and len(frames[0]) <= 2*1024*1024:
                    row["frame"] = frames[0]
                    index = run.rfind("Iteration")
                    marker = _ITER.match(run, index) if index >= 0 else None
                    row["newer_cycle_seen"] = pending or bool(marker and int(marker[1]) > max(history))
                    # A newer electronic cycle cannot supply the stop of an earlier force table.
                    if (not pending and row["outcar_run"] == "closed"
                            and marker and int(marker[1]) == max(history)):
                        terminal = run[marker.end():].partition("General timing and accounting")[0]
                        if terminal.count("TOTAL-FORCE") == 1:
                            row["terminal_ionic_accuracy_reported"] = bool(re.search(
                                r"(?im)^[ \t]*reached required accuracy\b", terminal.partition("TOTAL-FORCE")[2],
                            ))
                else:
                    row["error"] = "latest_complete_neb_frame_unverified"
        except (OSError, ValueError) as exc:
            if restart:
                raise ValueError("neb_restart_source_invalid:"+image+":"+str(exc)) from exc
            row["error"] = "neb_image_read_failed:"+image
            row["failed_file"] = current_file
            required = ("POSCAR",) if image in (ids[0], ids[-1]) else ("POSCAR", "OSZICAR", "OUTCAR")
            missing = []
            for leaf in required:
                try:
                    os.stat(os.path.join(folder, leaf), follow_symlinks=False)
                except FileNotFoundError:
                    missing.append(image+"/"+leaf)
                except OSError:
                    pass  # An inaccessible source is not known to be absent.
            row["missing_files"] = missing
            row["file_issue"] = (
                "missing" if isinstance(exc, FileNotFoundError)
                else "unreadable" if isinstance(exc, OSError)
                else "invalid_or_incomplete"
            )
    if restart:
        for path, before in stamps.items():
            info = os.stat(path, follow_symlinks=False)
            if before != (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns):
                raise ValueError("neb_restart_source_changed")
    return result


if __name__ == "__main__":
    try:
        snapshot = read_band(sys.argv[1], sys.argv[2] != "diagnose", int(sys.argv[3]), sys.argv[2] == "inherit")
    except (OSError, ValueError) as error:
        snapshot = {"error": str(error)}
    print(json.dumps(snapshot, separators=(",", ":"), allow_nan=False))
