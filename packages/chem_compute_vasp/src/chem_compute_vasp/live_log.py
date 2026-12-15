"""Bounded, process-local observations of growing VASP text logs."""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Iterable
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any, BinaryIO

from chem_compute_vasp.input_validation import last_finite_record_float
from chem_compute_vasp.text_output import outcar_collector

_HISTORY = 12
_HEADER = re.compile(r"(?im)^[ \t]*vasp\.\d")


class OszicarSteps:
    """Use identical record and numeric parsing for live and collected outputs."""

    def __init__(self, *, live: bool = False):
        self.live = live
        self.steps: list[dict] = []
        self.count = self.electronic = self.pending = 0
        self.last: dict | None = None
        self.segment = 1

    def consume(self, lines: Iterable[str]) -> None:
        for line in lines:
            step = re.match(r"^\s*(\d+)\s+F=", line)
            if step:
                index = int(step[1])
                if self.live and self.steps and index <= self.steps[-1]["step"]:
                    self.segment += 1
                    self.steps.clear()
                    self.count = 0
                    self.electronic = self.pending
                    if not self.pending:
                        self.last = None
                self.steps.append({
                    "step": index,
                    "free_energy": last_finite_record_float(line, r"\bF[ \t]*="),
                    "e0": last_finite_record_float(line, r"\bE0[ \t]*="),
                    "delta_e": last_finite_record_float(line, r"\bd[ \t]+E[ \t]*="),
                    "raw": line.strip(),
                })
                self.count += 1
                self.pending = 0
                if self.live:
                    del self.steps[:-_HISTORY]
            elif re.match(r"^\s*(DAV|RMM|CG)\s*:", line):
                self.electronic += 1
                self.pending += 1
                match = re.match(
                    r"^\s*(?:DAV|RMM|CG)\s*:\s*(\d+)\s+\S+\s+"
                    r"([+-]?(?:\d+\.\d+|\.\d+|\d+)(?:[Ee][+-]?\d+)?)\s+"
                    r"([+-]?(?:\d+\.\d+|\.\d+|\d+)(?:[Ee][+-]?\d+)?)",
                    line,
                )
                if match:
                    self.last = {
                        "iteration": int(match[1]),
                        "delta_energy_ev": float(match[2]),
                        "delta_eigenvalue_ev": float(match[3]),
                        "raw": line.strip(),
                    }
                elif self.live:
                    self.last = None

    def result(self) -> dict:
        return {
            "ionic_steps": self.steps,
            "ionic_step_count": self.count,
            "electronic_step_count": self.electronic,
            "last_electronic_step": self.last,
            "last_free_energy": self.steps[-1]["free_energy"] if self.steps else None,
        }


def _stamp(stat: os.stat_result) -> tuple[int, ...]:
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _structure(path: Path) -> tuple[int, ...] | None:
    try:
        return _stamp(path.stat())
    except FileNotFoundError:
        return None


def _sample(file: BinaryIO, size: int) -> tuple[bytes, int]:
    """Check a bounded prefix, midpoint and previous end on growth."""
    digest = hashlib.sha256()
    total = 0
    for start in sorted({0, max(0, size // 2 - 256), max(0, size - 512)}):
        file.seek(start)
        block = file.read(min(size - start, 512))
        total += len(block)
        digest.update(block)
    return digest.digest(), total


class _Cursor:
    def __init__(self):
        self.lock = Lock()
        self.stamp: tuple[int, ...] | None = None
        self.poscar: tuple[int, ...] | None = None
        self.offset = 0
        self.segment = 1
        self.signature = b""

    def reset(self, path: Path, kind: str) -> None:
        self.offset = 0
        self.segment = 1
        self.header_seen = False
        if kind == "OUTCAR":
            self.consume, self.snapshot = outcar_collector(path, history_limit=_HISTORY)
        else:
            self.steps = OszicarSteps(live=True)
            self.snapshot = self.steps.result

    def feed(self, chunk: str, structure: Path, kind: str) -> None:
        if kind == "OSZICAR":
            self.steps.consume(chunk.splitlines())
            self.segment = self.steps.segment
            return
        start = 0
        for match in _HEADER.finditer(chunk):
            if self.header_seen or self.offset or chunk[:match.start()].strip():
                self.consume, self.snapshot = outcar_collector(structure, history_limit=_HISTORY)
                self.segment += 1
            self.header_seen = True
            start = match.start()
        self.consume(chunk[start:])


@lru_cache(maxsize=128)
def _cursor(path: Path, kind: str) -> _Cursor:
    return _Cursor()


def observe_log(path: Path, kind: str, buffer_bytes: int = 262_144) -> dict[str, Any]:
    """Read only new complete lines. A monitoring observation cannot attest a file hash."""
    if buffer_bytes < 128:
        raise ValueError("buffer_bytes must be at least 128")
    cursor = _cursor(path, kind)
    structure = path.parent / "POSCAR"
    with cursor.lock, path.open("rb") as stream:
        before = _stamp(os.fstat(stream.fileno()))
        poscar = _structure(structure) if kind == "OUTCAR" else None
        previous = cursor.stamp
        # Do not reuse partially advanced state after an exception or racing writer.
        cursor.stamp = None
        size = before[2]
        checked = 0
        strategy = "initial" if previous is None else "rescan"
        if previous and previous[:2] == before[:2] and cursor.poscar == poscar:
            if before == previous:
                strategy = "reuse"
            elif size > previous[2]:
                signature, checked = _sample(stream, previous[2])
                if signature == cursor.signature:
                    strategy = "append"
        if strategy in {"initial", "rescan"}:
            cursor.reset(structure, kind)
        start = cursor.offset
        consumed = 0
        if strategy != "reuse":
            stream.seek(start)
            block = bytearray()
            limit = max(65_536, buffer_bytes)
            while remaining := size - start - consumed:
                line = stream.readline(min(remaining, limit + 1))
                if len(line) > limit:
                    raise ValueError("log_line_exceeds_buffer_limit")
                consumed += len(line)
                if not line.endswith(b"\n"):
                    break
                block.extend(line)
                if len(block) >= buffer_bytes:
                    cursor.feed(block.decode("utf-8", errors="replace"), structure, kind)
                    cursor.offset += len(block)
                    block.clear()
            if block:
                cursor.feed(block.decode("utf-8", errors="replace"), structure, kind)
                cursor.offset += len(block)
            cursor.signature, sampled = _sample(stream, size)
            checked += sampled
        metadata = {
            "read_strategy": strategy, "source_bytes": size, "consumed_bytes": consumed,
            "verification_bytes": checked, "bytes_read": consumed + checked,
            "consumed_byte_ranges": [[start, start + consumed]] if consumed else [],
            "scientific_qualification_status": "not_evaluated", "can_promote_to_success": False,
            "observation_scope": "local_progress_only", "history_limit": _HISTORY,
            "prefix_verification": "sampled_on_growth",
        }
        if (before != _stamp(os.fstat(stream.fileno())) or before != _stamp(path.stat())
                or (kind == "OUTCAR" and _structure(structure) != poscar)):
            return dict(metadata, status="partial", source_unchanged=False, truncated=True,
                        warnings=["source_changed_during_read"])
        cursor.stamp, cursor.poscar = before, poscar
        result = deepcopy(cursor.snapshot())
        pending = size - cursor.offset
        incomplete = bool(pending or result.get("force_table_pending"))
        return dict(result, **metadata, status="partial" if incomplete else "ok",
                    source_unchanged=True, truncated=incomplete, segment=cursor.segment,
                    pending_bytes=pending, complete_line_offset=cursor.offset)
