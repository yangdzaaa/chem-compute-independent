"""Read a bounded band snapshot. This module also runs on stdlib-only remote hosts."""
import json
import math
import os
import re
import stat
import sys

_NUMBER = r"[-+0-9.Ee]+"
_FORCE = re.compile(r"^[ \t]*POSITION\s+TOTAL-FORCE\b", re.M)
_ITER = re.compile(r"\bIteration\s+(\d+)\s*\(\s*\d+\s*\)")


def _number(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("nonfinite_neb_value")
    return result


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


def _frames(text, history, moments=None):
    """Keep positions and tangents together, before the next SCF iteration."""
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
        total = re.search(r"free\s+energy\s+TOTEN\s*=\s*("+_NUMBER+r")\s+eV", block)
        summary = re.search(r"FORCES:\s*max atom,\s*RMS\s+("+_NUMBER+r")\s+"+_NUMBER+r"\s", block)
        if not total or not summary or total.end() >= summary.start() or "NEB:" not in block[:summary.start()]:
            continue
        # Compare to the precision actually printed by OSZICAR.
        target = history[step]["energy_ev"]
        if abs(_number(total[1]) - target) > max(6e-6, abs(target)*6e-8):
            continue
        value = _number(summary[1])
        if value < 0:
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
            yield block[:summary.end()]


def ionic_history(osz, history_steps):
    history = {}
    for line in osz.splitlines(keepends=True):
        item = re.match(r"^\s*(\d+)\s+F=\s*("+_NUMBER+r")\s+E0=", line)
        if item and line.endswith("\n"):
            mag = re.search(r"\bmag=\s*("+_NUMBER+r")\s*$", line)
            step = int(item[1])
            if step < 1:
                raise ValueError("neb_step_invalid")
            if history and step != max(history)+1:
                history.clear()
            history[step] = dict(step=step, energy_ev=_number(item[2]),
                                 magnetization_mu_b=_number(mag[1]) if mag else None)
            if len(history) > history_steps:
                del history[min(history)]
    return history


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
    entries = re.sub(r"[#!][^\n]*", "", incar).replace(";", "\n")
    counts = re.findall(r"^\s*IMAGES\s*=\s*(\d+)\s*$", entries, re.I | re.M)
    if len(counts) != 1 or not 1 <= int(counts[0]) <= 32:
        raise ValueError("neb_images_invalid")
    ids = [f"{i:02d}" for i in range(int(counts[0])+2)]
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
