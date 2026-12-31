"""Read only explicitly named local VASP siblings, retaining compact verified labels."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from chem_compute_core.runtime_support import JsonDict
from chem_compute_vasp.relaxation_forecast import Observation, estimate, observation
from chem_compute_vasp.relaxation_progress import recovery_assessment

_FILES = ("INCAR", "POSCAR", "KPOINTS", "OUTCAR", "OSZICAR", "CONTCAR", "vasp.err", "runbook.md")
_POTENTIAL = re.compile(r"^[ \t]*TITEL[ \t]*=[ \t]*([^\r\n]+)", re.M)
Stamp = tuple[tuple[int, ...], ...]


def stamp(directory: Path) -> Stamp:
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("invalid_trajectory_directory")
    rows: list[tuple[int, ...]] = []
    for name in _FILES:
        path = directory / name
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError("unsafe_trajectory_source")
        try:
            info = path.stat()
        except FileNotFoundError:
            rows.append(())
        else:
            rows.append((info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
    return tuple(rows)


def diagnose(arguments: JsonDict) -> tuple[JsonDict, tuple[str, ...]]:
    from servers.vasp_convergence import vasp_diagnose_convergence

    titles: list[str] = []

    def capture(block: str) -> None:
        titles.extend(match[1].strip() for match in _POTENTIAL.finditer(block))

    return vasp_diagnose_convergence({**arguments, "_forecast_initial_geometry": True},
                                     observe_outcar=capture), tuple(titles)


def _sample(
    folder: Path, before: Stamp, parent: str, diagnosis: JsonDict, potentials: tuple[str, ...], historical: bool
) -> Observation:
    row = observation(
        diagnosis, parent, poscar=(folder / "POSCAR").read_text(encoding="utf-8"),
        incar=(folder / "INCAR").read_text(encoding="utf-8"),
        potentials=potentials, historical=historical,
    )
    if stamp(folder) != before:
        raise ValueError("trajectory_source_changed")
    return row


@lru_cache(maxsize=128)
def _verified(folder: Path, before: Stamp, parent: str, digest: str) -> Observation:
    diagnosis, potentials = diagnose({"workdir": str(folder)})
    if (diagnosis.get("outcar_summary") or {}).get("source_sha256") != digest:
        raise ValueError("historical_outcar_digest_mismatch")
    recovery_assessment(diagnosis)
    return _sample(folder, before, parent, diagnosis, potentials, True)


def forecast(
    folder: Path, before: Stamp, diagnosis: JsonDict, potentials: tuple[str, ...], request: JsonDict
) -> JsonDict:
    target = _sample(folder, before, request["parent_id"], diagnosis, potentials, False)
    histories = {}
    sources = {folder: before}
    for split in ("calibration", "validation"):
        rows = []
        for index, record in enumerate(request[split]):
            name = record["sibling"]
            if not name.strip() or name in {".", ".."} or "/" in name or "\\" in name or ":" in name:
                raise ValueError("invalid_trajectory_directory")
            directory = folder.parent / name
            if directory in sources:
                raise ValueError("nonindependent_trajectories")
            try:
                sources[directory] = stamp(directory)
                rows.append(_verified(directory, sources[directory], record["parent_id"], record["outcar_sha256"]))
            except (OSError, ValueError, RuntimeError, LookupError, TypeError, ArithmeticError) as exc:
                reason = "unreadable_trajectory"
                if isinstance(exc, ValueError) and re.fullmatch(r"[a-z_]{1,64}", str(exc)):
                    reason = str(exc)
                return dict(status="insufficient_evidence", reason=reason, prediction_interval=None,
                            invalid_source={"split": split, "index": index}, advisory_only=True)
        histories[split] = rows
    if any(stamp(path) != version for path, version in sources.items()):
        raise ValueError("trajectory_source_changed")
    return estimate(target, histories["calibration"], histories["validation"], request["coverage"])
