"""Read a bounded band snapshot. This module also runs on stdlib-only remote hosts."""
import json
import math
import os
import re
import stat
import sys

_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?"
_FORCE = re.compile(r"^[ \t]*POSITION\s+TOTAL-FORCE\b", re.M)
_ITER = re.compile(r"\bIteration\s+(\d+)\s*\(\s*\d+\s*\)")


def _number(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("nonfinite_neb_value")
    return result


def ionic_footer(line: str) -> "tuple[int, float | None, float | None] | None":
    """A torn F/E0 footer supersedes earlier steps, unlike a pending DAV line."""
    start = re.match(r"\s*(\d+)\s+F\s*=", line)
    if not start:
        return None
    step = int(start[1])
    values = re.match(r"\s*("+_NUMBER+r")\s+E0\s*=\s*("+_NUMBER+r")(?=\s|$)", line[start.end():])
    if step > 0 and values:
        energy, e0 = float(values[1]), float(values[2])
        if math.isfinite(energy) and math.isfinite(e0):
            return step, energy, e0
    return step, None, None


def frame_energy(text: str) -> "float | None":
    """Require a single total in eV after the force table, never an SCF subtotal."""
    totals = re.findall(r"(?im)^[ \t]*(?:free[ \t]+energy[ \t]+)?TOTEN\b([^\r\n]*)", text)
    if len(totals) == 1:
        value = re.fullmatch(r"\s*=\s*("+_NUMBER+r")\s+eV\s*", totals[0])
        if value and math.isfinite(float(value[1])):
            return float(value[1])
    return None


def optimizer_summary(text: str) -> "tuple[int, float] | None":
    """The maximum and RMS must come from one unambiguous post-projection row."""
    rows = list(re.finditer(r"(?m)^[ \t]*FORCES:[ \t]*max atom\b[^\r\n]*", text))
    if len(rows) != 1 or "NEB:" not in text[:rows[0].start()]:
        return None
    match = re.fullmatch(r"\s*FORCES:\s*max atom,\s*RMS\s*=?\s+("+_NUMBER+r")\s+("+_NUMBER+r")\s*", rows[0][0])
    if match and all(0 <= float(value) < math.inf for value in match.groups()):
        return rows[0].end(), float(match[1])
    return None


def _moment_totals(block):
    """Read the last collinear projection in this iteration only."""
    headers = list(re.finditer(r"^[ \t]*magnetization\s*\(([xyz])\)[ \t]*$", block, re.M))
    if not headers or any(h[1] != "x" for h in headers):
        return None
    lines = iter(line.split() for line in block[headers[-1].end():].splitlines() if line.strip())
    columns = next(lines, [])
    if columns[:3] != ["#", "of", "ion"] or columns[-1] != "tot" or set("".join(next(lines, []))) != {"-"}:
        return None
    values = []
    width = len(columns)-2
    try:
        for fields in lines:
            if set("".join(fields)) == {"-"}:
                footer = next(lines, [])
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


def current_neb_run(text: str) -> str:
    """An appended restart may repeat an ionic step and its energy."""
    start = previous = 0
    for marker in re.finditer(r"(?im)^[ \t]*vasp\.\d|\bIteration\s+(\d+)\s*\(\s*1\s*\)", text):
        step = int(marker[1] or 0)
        if step <= previous:
            start = marker.start()
        previous = step
    return text[start:]


def _frames(text, history, moments=None):
    """Keep positions and tangents together, before the next SCF iteration."""
    text = current_neb_run(text)
    starts = list(_FORCE.finditer(text))
    iterations = list(_ITER.finditer(text))
    for index in reversed(range(len(starts))):
        start = starts[index].start()
        stop = starts[index + 1].start() if index + 1 < len(starts) else len(text)
        following = _ITER.search(text, start, stop)
        block = text[start:following.start() if following else stop]
        while iterations and iterations[-1].start() >= start:
            iterations.pop()
        step = int(iterations[-1][1]) if iterations else None
        if step not in history:
            continue
        summary = optimizer_summary(block)
        if summary is None:
            continue
        end, value = summary
        total = frame_energy(block[:end])
        if total is None:
            continue
        # Compare to the precision actually printed by OSZICAR.
        target = history[step]["energy_ev"]
        if abs(total - target) > max(6e-6, abs(target)*6e-8):
            continue
        if "optimizer_max_ev_per_ang" in history[step]:
            history[step]["optimizer_max_ev_per_ang"] = None
            if moments is not None:
                moments.pop(str(step), None)
        else:
            history[step]["optimizer_max_ev_per_ang"] = value
            if moments is not None:
                segment = text[iterations[-1].start():following.start() if following else stop]
                moments[str(step)] = _moment_totals(segment)
        if step == max(history):
            yield block[:end]


def ionic_history(osz, history_steps):
    history = {}
    for line in osz.splitlines(keepends=True):
        item = ionic_footer(line)
        if item:
            step, energy, _ = item
            if energy is None or not line.endswith("\n"):
                history.clear()
                continue
            mag = re.search(r"\bmag=\s*("+_NUMBER+r")\s*$", line)
            if history and step != max(history)+1:
                history.clear()
            history[step] = dict(step=step, energy_ev=energy,
                                 magnetization_mu_b=_number(mag[1]) if mag else None)
            if len(history) > history_steps:
                del history[min(history)]
    return history


def declared_image_count(incar: str) -> "int | None":
    """Distinguish an absent IMAGES tag from conflicting or malformed declarations."""
    entries = re.sub(r"[#!][^\n]*", "", incar).replace(";", "\n")
    counts = re.findall(r"^[ \t]*IMAGES[ \t]*=([^\n]*)", entries, re.I | re.M)
    if not counts:
        return None
    value = counts[0].strip()
    if len(counts) != 1 or not re.fullmatch(r"[0-9]{1,2}", value) or not 1 <= int(value) <= 32:
        raise ValueError("neb_images_invalid")
    return int(value)


def image_role(image_id: str, final_index: "int | None") -> str:
    if int(image_id) == 0:
        return "initial"
    return "final" if int(image_id) == final_index else "internal"


def read_band(root, restart=False, history_steps=3, inherit_settings=False):
    root = os.path.abspath(root)
    if os.path.realpath(root) != root:
        raise ValueError("neb_source_symlink")
    stamps = {}

    def read(name, limit=1024*1024, tail=False):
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
    if sorted(name for name in os.listdir(root) if name.isdigit()) != ids:
        raise ValueError("neb_image_sequence_invalid")
    result = {"incar": incar, "images": {}}
    if inherit_settings:
        result["kpoints"] = read("KPOINTS", 65536)
    for image in ids:
        folder = os.path.join(root, image)
        if os.path.islink(folder) or not os.path.isdir(folder):
            raise ValueError("neb_image_directory_invalid:"+image)
        row = result["images"][image] = {}
        try:
            row["poscar"] = read(image+"/POSCAR")
            if image in (ids[0], ids[-1]):
                continue
            osz = read(image+"/OSZICAR", tail=True)
            history = ionic_history(osz, history_steps)
            if not history:
                raise ValueError("neb_ionic_summary_missing:"+image)
            if restart:
                row["contcar"] = read(image+"/CONTCAR")
            else:
                out = read(image+"/OUTCAR", 8*1024*1024, tail=True)
                row["moments"] = {}
                frames = list(_frames(out, history, row["moments"]))
                if len(frames) == 1 and len(frames[0]) <= 2*1024*1024:
                    row["frame"] = frames[0]
                else:
                    row["error"] = "latest_complete_neb_frame_unverified"
            row["history"] = [history[k] for k in sorted(history)]
        except (OSError, ValueError) as exc:
            if restart:
                raise ValueError("neb_restart_source_invalid:"+image+":"+str(exc)) from exc
            row["error"] = "neb_image_read_failed:"+image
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
