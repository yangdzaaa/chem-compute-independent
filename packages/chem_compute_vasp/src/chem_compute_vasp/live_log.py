"""Bounded observations of growing VASP text logs."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
from collections.abc import Iterable
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from time import monotonic, time_ns
from typing import Any, BinaryIO

from chem_compute_vasp.input_validation import last_finite_record_float
from chem_compute_vasp.text_output import _OUTCAR_MAGNETIZATION_RECORD, outcar_collector

_HISTORY = 12
_CACHE_LOCK = Lock()
_CHECKPOINT_LIMIT = 4 * 1024 * 1024
# A corrected OSZICAR row count should not force replay of unrelated large OUTCARs.
_CHECKPOINT_VERSION = {"OUTCAR": "vasp-live-log-v17", "OSZICAR": "vasp-live-log-v16"}
_NUMBER = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)"
OSZICAR_ELECTRONIC_PREFIX = re.compile(r"^[ \t]*(?:DAV|RMM|CGA|CG)[ \t]*:", re.M)
_ELECTRONIC_ROW = re.compile(
    rf"\s*(\d+)\s+{_NUMBER}\s+{_NUMBER}\s+{_NUMBER}(?=\s|$)"
)
_MARKERS = re.compile(
    r"(?im)^[ \t]*(?P<header>vasp\.\d)"
    r"|^.*?\bIteration[ \t]+(?P<ionic>\d+)\([ \t]*1\)"
    r"|^[ \t]*(?P<tag>NELM|IBRION|NSW|POTIM|EDIFFG?|ISIF|ENCUT)[ \t]*=[ \t]*(?P<value>[^;\s!#]+)"
)


@dataclass
class OszicarLocations:
    """Optional footer index for a recovery report when no force log was collected."""

    source: dict[str, Any] = field(default_factory=dict)
    rows: list[dict[str, Any]] = field(default_factory=list)
    line: int = 0
    segment: int = 1
    pending: int = 0
    last_n: int | None = None
    electronic_line: int | None = None
    partial_line: int | None = None
    unclosed_groups: int = 0

    def electronic(self, n: int | None) -> None:
        if n == 1 and self.pending:
            # A restarted SCF sequence without an ionic footer has no reliable step number.
            self.unclosed_groups += 1
            self.pending = 0
        self.pending += 1
        self.electronic_line = self.line
        self.last_n = n

    def footer(self, step: int, valid: bool) -> None:
        if self.rows and step <= self.rows[-1]["ionic_iteration"]:
            self.segment += 1
            self.rows.clear()
        self.rows.append({
            "ionic_iteration": step, "footer_line": self.line,
            "electronic_line": self.electronic_line, "observed_electronic_rows": self.pending,
            "printed_n": self.last_n if self.electronic_line == self.line - 1 and valid else None,
        })
        self.pending = 0
        self.last_n = self.electronic_line = None


class OszicarSteps:
    """Use identical record and numeric parsing for live and collected outputs."""

    def __init__(self, *, live: bool = False):
        self.live = live
        self.steps: list[dict] = []
        self.first: dict | None = None
        self.count = self.total_count = self.electronic = self.pending = 0
        self.last_completed_cycle_electronic_steps = 0
        self.last_completed_iteration: int | None = None
        self.last: dict | None = None
        self.segment = 1

    def consume(self, lines: Iterable[str], *, locations: OszicarLocations | None = None) -> None:
        for line in lines:
            if locations is not None:
                locations.line += 1
                if not line.endswith("\n"):
                    # Keep legacy raw parsing intact but never close a cycle on a partial line.
                    locations.partial_line = locations.line
                    locations = None
            step = re.match(r"^\s*(\d+)\s+(?:T=\s*\S+\s+E=\s*\S+\s+)?F\s*=", line)
            if step:
                index = int(step[1])
                if self.live and self.steps and index <= self.steps[-1]["step"]:
                    self.segment += 1
                    self.steps.clear()
                    self.first = None
                    self.count = 0
                    self.electronic = self.pending
                # An ionic footer with no electronic rows cannot inherit the
                # previous cycle's EDIFF evidence, even on a sealed full read.
                if not self.pending:
                    self.last = None
                self.steps.append({
                    "step": index,
                    "free_energy": last_finite_record_float(line, r"\bF[ \t]*="),
                    "e0": last_finite_record_float(line, r"\bE0[ \t]*="),
                    "delta_e": last_finite_record_float(line, r"\bd[ \t]+E[ \t]*="),
                    "raw": line.strip(),
                })
                if self.live and re.search(r"\bmag[ \t]*=", line):
                    self.steps[-1]["magnetization_mu_b"] = last_finite_record_float(line, r"\bmag[ \t]*=")
                self.count += 1
                self.total_count += 1
                self.last_completed_cycle_electronic_steps = self.pending
                self.last_completed_iteration = self.last["iteration"] if self.last else None
                if self.first is None:
                    self.first = self.steps[-1]
                if locations is not None:
                    locations.footer(index, self.steps[-1]["free_energy"] is not None)
                self.pending = 0
                if self.live:
                    del self.steps[:-_HISTORY]
            elif prefix := OSZICAR_ELECTRONIC_PREFIX.match(line):
                self.electronic += 1
                self.pending += 1
                match = _ELECTRONIC_ROW.match(line, prefix.end())
                if match:
                    energy, delta_e, delta_eps = map(float, match.groups()[1:])
                    self.last = ({
                        "iteration": int(match[1]), "delta_energy_ev": delta_e,
                        "delta_eigenvalue_ev": delta_eps, "raw": line.strip(),
                    } if all(map(math.isfinite, (energy, delta_e, delta_eps))) else None)
                else:
                    self.last = None
                if locations is not None:
                    locations.electronic(self.last["iteration"] if self.last else None)

    def result(self) -> dict:
        result = {
            "ionic_steps": self.steps,
            "ionic_step_count": self.count,
            "electronic_step_count": self.electronic,
            "last_electronic_step": self.last,
            "last_free_energy": self.steps[-1]["free_energy"] if self.steps else None,
        }
        if self.live:
            result["first_ionic_step"] = self.first
        if self.live or self.pending:
            result["pending_electronic_steps"] = self.pending
        return result


def _stamp(stat: os.stat_result) -> tuple[int, ...]:
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _structure(path: Path) -> tuple[int, ...] | None:
    try:
        return _stamp(path.stat())
    except FileNotFoundError:
        return None


def _log_version(path, kind, policy, source, poscar, incar) -> str:
    return hashlib.sha256(repr((_CHECKPOINT_VERSION[kind], str(path), kind, policy, source, poscar, incar)).encode()).hexdigest()


def current_outcar_version(path: Path, policy: str) -> str | None:
    """Check the identity of an existing monitoring observation without loading a cursor."""
    try:
        source = path.stat()
        if not stat.S_ISREG(source.st_mode) or (policy == "append_only" and not _append_only_flags(source)):
            return None
        return _log_version(path, "OUTCAR", policy, _stamp(source),
                            _structure(path.parent / "POSCAR"), _structure(path.parent / "INCAR"))
    except OSError:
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


def _checkpoint_file(path: Path, kind: str, prefix_verification: str) -> Path | None:
    if not (root := os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT")):
        return None
    folder = Path(root).resolve() / _CHECKPOINT_VERSION[kind]
    try:
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not folder.is_symlink():
            namespace = kind + ":" + prefix_verification
            key = hashlib.sha256(os.fsencode(path) + b"\0" + namespace.encode()).hexdigest()
            return folder / (key + ".json")
    except OSError:
        pass
    return None


def _read_checkpoint(path: Path) -> tuple[dict, int]:
    size = 0
    try:
        if not path.is_file() or path.is_symlink():
            return {}, size
        with path.open("rb") as stream:
            encoded = stream.read(_CHECKPOINT_LIMIT + 1)
        size = len(encoded)
        if size <= _CHECKPOINT_LIMIT:
            record = json.loads(encoded)
            body = record["state"].encode()
            if record["sha256"] == hashlib.sha256(path.name.encode() + body).hexdigest():
                return json.loads(body), size
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        pass
    return {}, size


def _write_checkpoint(path: Path, state: dict) -> int:
    temp = None
    try:
        body = json.dumps(state, allow_nan=False, separators=(",", ":"))
        checksum = hashlib.sha256(path.name.encode() + body.encode()).hexdigest()
        encoded = json.dumps({"state": body, "sha256": checksum}).encode()
        if len(encoded) > _CHECKPOINT_LIMIT:
            return 0
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            stream.write(encoded)
        temp.replace(path)
        return len(encoded)
    except (OSError, ValueError, TypeError):
        return 0
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def _check_deadline(deadline: float | None) -> None:
    if deadline is not None and monotonic() >= deadline:
        raise TimeoutError("incremental_parser_timeout")


@contextmanager
def _read_lock(lock, deadline):
    if deadline is None:
        with lock:
            yield
        return
    if not lock.acquire(timeout=max(0., deadline - monotonic())):
        raise TimeoutError("incremental_parser_timeout")
    try:
        _check_deadline(deadline)
        yield
    finally:
        lock.release()


def _open_regular(path: Path):
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("incremental_requires_regular_file")
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def _append_only_flags(source: os.stat_result) -> int:
    """Read append-only protection supplied by the local filesystem."""
    flags = getattr(stat, "UF_APPEND", 0) | getattr(stat, "SF_APPEND", 0)
    return getattr(source, "st_flags", 0) & flags


class _Cursor:
    def __init__(self):
        self.lock = Lock()
        self.stamp: tuple[int, ...] | None = None
        self.poscar: tuple[int, ...] | None = None
        self.incar: tuple[int, ...] | None = None
        self.offset = 0
        self.segment = 1
        self.signature = b""
        self.pending_moment = False
        self.saved_summary: dict[str, Any] = {}
        self.checkpoint_target: Path | None = None

    def reset(self, path: Path, kind: str, state: dict | None = None) -> None:
        self.offset = 0
        self.segment = 1
        self.header_seen = False
        self.ionic = 0
        self.settings: dict[str, float] = {}
        self.parser_state = state if state is not None else {}
        if kind == "OUTCAR":
            self.consume, self.snapshot = outcar_collector(
                path, history_limit=_HISTORY, checkpoint=self.parser_state, project_lattice_forces=True,
            )
        else:
            self.steps = OszicarSteps(live=True)
            vars(self.steps).update(self.parser_state)
            self.snapshot = self.steps.result

    def restore(self, source: dict, structure: Path, kind: str, poscar, before) -> bool:
        try:
            if (kind == "OUTCAR" and source["parser"]["forces"]["lattice"] is not None
                    and tuple(source["incar"] or ()) != (self.incar or ())):
                return False
            stamp = tuple(source["stamp"])
            recorded_poscar = tuple(source["poscar"]) if source["poscar"] is not None else None
            if (len(stamp) != len(before) or stamp[:2] != before[:2] or stamp[2] > before[2]
                    or not 0 <= source["offset"] <= stamp[2] or poscar != recorded_poscar):
                return False
            self.reset(structure, kind, source["parser"])
            self.offset, self.segment = source["offset"], source["segment"]
            self.header_seen, self.ionic, self.settings = source["header_seen"], source["ionic"], source["settings"]
            self.signature = bytes.fromhex(source["signature"])
            self.pending_moment = source.get("pending_moment", False)
            self.save_summary(kind)
            self.stamp, self.poscar = stamp, recorded_poscar
            return True
        except (KeyError, ValueError, TypeError):
            return False

    def export(self) -> dict:
        return {
            "incar": self.incar,
            "stamp": self.stamp, "poscar": self.poscar, "offset": self.offset, "segment": self.segment,
            "header_seen": self.header_seen, "ionic": self.ionic, "settings": self.settings,
            "signature": self.signature.hex(),
            **({"pending_moment": True} if self.pending_moment else {}),
            "parser": vars(self.steps) if hasattr(self, "steps") else self.parser_state,
        }

    def save_summary(self, kind: str) -> None:
        self.saved_summary = deepcopy(self.snapshot())
        if kind == "OUTCAR":
            if self.pending_moment:
                self.saved_summary["last_reported_total_moment_mu_b"] = None
            self.saved_summary["executed_optimization_settings"] = self.settings.copy()

    def feed(self, chunk: str, structure: Path, kind: str) -> None:
        if kind == "OSZICAR":
            self.steps.consume(chunk.splitlines())
            self.segment = self.steps.segment
            return
        start = 0
        # Split inline INCAR assignments outside comments while keeping offsets
        # into the original stream for restart detection.
        markers = chunk
        if ";" in chunk:
            markers = re.sub(r"[!#][^\n]*|;", lambda m: "\n" if m[0] == ";" else m[0], chunk)
        for match in _MARKERS.finditer(markers):
            tag = match["tag"]
            value = None
            if tag:
                try:
                    value = float(match["value"].upper().replace("D", "E"))
                except ValueError:
                    continue
                if not math.isfinite(value):
                    continue
                tag = tag.upper()
            ionic = int(match["ionic"]) if match["ionic"] else None
            restart = (
                (match["header"] and (self.header_seen or self.ionic))
                or (ionic is not None and self.ionic > 0 and ionic <= self.ionic)
                or (self.ionic and tag in self.settings and value != self.settings[tag])
            )
            if restart:
                self.parser_state = {}
                self.consume, self.snapshot = outcar_collector(
                    structure, history_limit=_HISTORY, checkpoint=self.parser_state, project_lattice_forces=True,
                )
                self.segment += 1
                self.ionic = 0
                self.settings.clear()
                start = match.start()
            if match["header"]:
                self.header_seen = True
            if tag:
                self.settings[tag] = value
            if ionic is not None:
                self.ionic = ionic
        self.consume(chunk[start:])


@lru_cache(maxsize=2048)
def _cursor(path: Path, kind: str, prefix_verification: str) -> _Cursor:
    return _Cursor()


def observe_log(
    path: Path, kind: str, buffer_bytes: int = 262_144, *, if_observation_version: str | None = None,
    persistent_cursor: bool = False, parse_timeout_seconds: float | None = None,
    requested_path: Path | None = None, prefix_verification: str = "sampled",
    repeat_problem_observations: bool = False,
) -> dict[str, Any]:
    """Read only new complete lines. A monitoring observation cannot attest a file hash."""
    if buffer_bytes < 128:
        raise ValueError("buffer_bytes must be at least 128")
    if prefix_verification not in {"sampled", "full", "append_only"}:
        raise ValueError("invalid_prefix_verification")
    if parse_timeout_seconds is not None and (
        not math.isfinite(parse_timeout_seconds) or not 0 < parse_timeout_seconds <= 300
    ):
        raise ValueError("incremental_timeout_out_of_range")
    deadline = monotonic() + parse_timeout_seconds if parse_timeout_seconds is not None else None
    with _CACHE_LOCK:
        cursor = _cursor(path, kind, prefix_verification)
    structure = path.parent / "POSCAR"
    incar = path.parent / "INCAR"
    with _read_lock(cursor.lock, deadline), _open_regular(path) as stream:
        opened = os.fstat(stream.fileno())
        before = _stamp(opened)
        append_only = prefix_verification == "append_only"
        flags = _append_only_flags(opened) if append_only else 0
        if append_only and not flags:
            # A cursor that was trusted while append-only protection was set
            # cannot bridge a period in which an owner or administrator could
            # rewrite the file.  Drop both in-memory and persisted state so a
            # later re-enabled flag causes a complete, independently verified
            # read.
            cursor.reset(structure, kind)
            cursor.stamp = None
            cursor.checkpoint_target = None
            checkpoint = _checkpoint_file(path, kind, prefix_verification)
            if checkpoint is not None:
                checkpoint.unlink(missing_ok=True)
            raise ValueError("incremental_append_only_protection_required")
        poscar = _structure(structure) if kind == "OUTCAR" else None
        input_stamp = _structure(incar)
        if (kind == "OUTCAR" and cursor.stamp and cursor.incar != input_stamp
                and cursor.parser_state["forces"]["lattice"] is not None):
            # A changed ISIF can invalidate all earlier mixed-mask projections.
            cursor.stamp = None
        cursor.incar = input_stamp
        target = _checkpoint_file(path, kind, prefix_verification) if persistent_cursor else None
        restored = False
        checkpoint_bytes_read = checkpoint_bytes_written = 0
        if target and cursor.stamp is None:
            saved, checkpoint_bytes_read = _read_checkpoint(target)
            restored = bool(saved and cursor.restore(saved, structure, kind, poscar, before))
        if restored:
            cursor.checkpoint_target = target
        previous = cursor.stamp
        # Do not reuse partially advanced state after an exception or racing writer.
        cursor.stamp = None
        size = before[2]
        checked = 0
        digest = hashlib.sha256() if prefix_verification == "full" else None
        strategy = "initial" if previous is None else "rescan"
        if previous and previous[:2] == before[:2] and cursor.poscar == poscar:
            if before == previous:
                strategy = "reuse"
            elif append_only and size > previous[2]:
                strategy = "append"
            elif size > previous[2]:
                if digest is None:
                    signature, checked = _sample(stream, previous[2])
                else:
                    # The saved offset excludes a trailing incomplete line.
                    while checked < cursor.offset:
                        block = stream.read(min(1024 * 1024, cursor.offset - checked))
                        if not block:
                            break
                        digest.update(block)
                        checked += len(block)
                        _check_deadline(deadline)
                    signature = digest.digest() if checked == cursor.offset else b""
                if signature == cursor.signature:
                    strategy = "append"
        if strategy in {"initial", "rescan"}:
            cursor.reset(structure, kind)
            if digest is not None:
                digest = hashlib.sha256()
        start = cursor.offset
        consumed = 0
        pending_moment = False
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
                    if kind == "OUTCAR":
                        pending_moment = bool(_OUTCAR_MAGNETIZATION_RECORD.search(line.decode(errors="replace")))
                    break
                block.extend(line)
                if len(block) >= buffer_bytes:
                    cursor.feed(block.decode("utf-8", errors="replace"), structure, kind)
                    if digest is not None:
                        digest.update(block)
                    cursor.offset += len(block)
                    block.clear()
                    _check_deadline(deadline)
            if block:
                cursor.feed(block.decode("utf-8", errors="replace"), structure, kind)
                if digest is not None:
                    digest.update(block)
                cursor.offset += len(block)
            if digest is None and not append_only:
                cursor.signature, sampled = _sample(stream, size)
                checked += sampled
            elif digest is not None:
                cursor.signature = digest.digest()
        metadata = {
            "read_strategy": strategy, "source_bytes": size, "consumed_bytes": consumed,
            "verification_bytes": checked, "bytes_read": consumed + checked,
            "consumed_byte_ranges": [[start, start + consumed]] if consumed else [],
            "scientific_qualification_status": "not_evaluated", "can_promote_to_success": False,
            "observation_scope": "local_progress_only", "history_limit": _HISTORY,
            "prefix_verification": {
                "full": "full_on_growth", "sampled": "sampled_on_growth", "append_only": "filesystem_append_only",
            }[prefix_verification],
        }
        _check_deadline(deadline)
        finished = os.fstat(stream.fileno())
        if (before != _stamp(finished) or before != _structure(path)
                or (append_only and _append_only_flags(finished) != flags)
                or (kind == "OUTCAR" and _structure(structure) != poscar)
                or _structure(incar) != input_stamp
                or (requested_path is not None and requested_path.resolve() != path)):
            return dict(metadata, status="partial", source_unchanged=False, truncated=True,
                        warnings=["source_changed_during_read"])
        cursor.stamp, cursor.poscar = before, poscar
        if strategy != "reuse":
            cursor.pending_moment = pending_moment
            cursor.save_summary(kind)
        if target and (strategy != "reuse" or cursor.checkpoint_target != target):
            checkpoint_bytes_written = _write_checkpoint(target, cursor.export())
            cursor.checkpoint_target = target if checkpoint_bytes_written else None
        elif strategy != "reuse":
            cursor.checkpoint_target = None
        pending = size - cursor.offset
        incomplete = bool(pending or cursor.saved_summary.get("force_table_pending"))
        version = _log_version(path, kind, prefix_verification, before, poscar, input_stamp)
        unchanged = version == if_observation_version
        repeat_problem = repeat_problem_observations and (incomplete or cursor.saved_summary.get("error_markers"))
        summary = deepcopy(cursor.saved_summary) if not unchanged or repeat_problem else {}
        return dict(summary, **metadata, status="partial" if incomplete else "ok", source_unchanged=True,
                    truncated=incomplete, segment=cursor.segment, pending_bytes=pending,
                    complete_line_offset=cursor.offset, observation_version=version, not_modified=unchanged,
                    observed_at_unix_ns=time_ns(), source_modified_at_unix_ns=before[3],
                    structure_modified_at_unix_ns=poscar[3] if poscar else None,
                    incar_modified_at_unix_ns=input_stamp[3] if input_stamp else None,
                    **({"parsed_prefix_sha256": cursor.signature.hex()} if digest is not None else {}),
                    **({"cursor_restored": restored and strategy in {"reuse", "append"},
                        "cursor_persisted": cursor.checkpoint_target == target and bool(target),
                        "checkpoint_bytes_read": checkpoint_bytes_read,
                        "checkpoint_bytes_written": checkpoint_bytes_written}
                       if persistent_cursor else {}))
