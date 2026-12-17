"""Inspect literal engine input and bounded native-log evidence before AIMD recovery."""

import hashlib
import re
from pathlib import PurePosixPath

from .aimd_cp2k_input import input_evidence as cp2k_input
from .aimd_pwscf import _DYNAMICS, _START, _VERSION
from .aimd_pwscf import input_evidence as qe_input
from .aimd_trajectory import _fingerprint, _receipt
from .aimd_trajectory_logs import _CP_RUN_TYPE, _CP_STEP

_LOG_WINDOW = 256 * 1024
_CP2K_VERSION = re.compile(r"^\s*CP2K\|\s+version string:\s+CP2K version\s+(\S+)")
_QE_PSEUDO = re.compile(r"^\s*PseudoPot\.\s*#\s*\d+\s+for\s+(\S+)\s+read from file:\s*(.*)$")


def _log_windows(path):
    stamp = _fingerprint(path)
    size = stamp[2]
    with path.open("rb") as handle:
        if size <= 2 * _LOG_WINDOW:
            windows = [handle.read(size)]
            read = len(windows[0])
        else:
            head = handle.read(_LOG_WINDOW)
            handle.seek(size - _LOG_WINDOW)
            tail = handle.read(_LOG_WINDOW)
            read = len(head) + len(tail)
            windows = [head, tail.partition(b"\n")[2]]
    if _fingerprint(path) != stamp:
        raise ValueError("engine stdout changed during inspection; retry after the current write")
    lines = [window.rpartition(b"\n")[0].decode("utf-8").splitlines() for window in windows]
    digests = [hashlib.sha256(window).hexdigest() for window in windows]
    return lines, dict(
        path=str(path),
        file_bytes=size,
        bytes_read=read,
        excerpt_only=len(windows) > 1,
        excerpt_sha256=digests,
        whole_file_sha256=None,
    )


def _qe_pseudos(head):
    files = {}
    for line, following in zip(head, [*head[1:], ""], strict=True):
        if (match := _QE_PSEUDO.match(line)) and (rendered := match[2] or following.strip()):
            files[match[1]] = PurePosixPath(rendered).name
    return files


def _log(engine, path):
    windows, evidence = _log_windows(path)
    head, tail = windows[0], windows[-1]
    lines = [line for window in windows for line in window]
    if engine == "cp2k":
        versions = [match[1] for line in lines if (match := _CP2K_VERSION.match(line))]
        mode = next((match[1].upper() for line in head if (match := _CP_RUN_TYPE.match(line))), None)
        last_step = next((int(match[1]) for line in reversed(tail) if (match := _CP_STEP.match(line))), None)
        signals = [
            "termination_seen" if line.lstrip().startswith("PROGRAM ENDED AT") else "error_seen"
            for line in tail
            if line.lstrip().startswith("PROGRAM ENDED AT") or "[ABORT]" in line
        ]
        reported_pseudos = {}
    else:
        headers = [line for line in lines if _START.match(line)]
        versions = [match[1] if (match := _VERSION.search(line)) else None for line in headers]
        mode = None
        last_step = next((int(match[1]) for line in reversed(tail) if (match := _DYNAMICS.match(line))), None)
        signals = [
            "termination_seen" if line.strip() == "JOB DONE." else "error_seen"
            for line in tail
            if line.strip() == "JOB DONE." or line.lstrip().startswith("Error in routine")
        ]
        reported_pseudos = _qe_pseudos(head)
    return evidence | dict(
        version=versions[0] if len(versions) == 1 else None,
        mode=mode,
        last_reported_tail_step=last_step,
        reported_pseudopotential_filenames=reported_pseudos,
        state=("multiple_run_headers" if len(versions) > 1 else signals[-1] if signals else "termination_unknown"),
        exit_code=None,
        geometry_or_scf_pairing="requires_trajectory_ingest",
    )


def inspect_engine_run(engine, input_path, output_path, dependencies, expected_version):
    input_receipt, input_stamp, _ = _receipt(input_path)
    if engine == "cp2k":
        metadata = cp2k_input(input_path)
        declarations = metadata.get("declared_dependencies", {})
    else:
        metadata, atoms = qe_input(input_path)
        metadata.update(atom_count=len(atoms), cell_angstrom=atoms.cell.array.tolist())
        declarations = {name: "pseudopotential" for name in metadata["pseudopotentials"].values()}
    unknown = sorted(dependencies.keys() - declarations.keys())
    if unknown:
        raise ValueError(f"artifact keys must match literal input file references: {unknown}")
    records = {
        str(path): _receipt(path) for path in set(dependencies.values())
    }
    missing = sorted(declarations.keys() - dependencies.keys())
    blockers = []
    if missing:
        blockers.append("declared_input_artifacts_missing")
    if metadata.get("status") == "unresolved_preprocessor_directives":
        blockers.append("cp2k_preprocessor_unresolved")
    log = _log(engine, output_path) if output_path is not None else None
    if expected_version is not None and (log is None or log["version"] != expected_version):
        blockers.append("engine_version_unverified_or_conflicting")
    if log is not None and log["version"] is None and "engine_version_unverified_or_conflicting" not in blockers:
        blockers.append("engine_version_unverified_or_conflicting")
    if log is not None:
        if log["excerpt_only"]:
            blockers.append("engine_log_middle_not_inspected")
        if log["state"] in {"multiple_run_headers", "error_seen"}:
            blockers.append(f"engine_log_{log['state']}")
        if engine == "cp2k" and log["mode"] and metadata.get("run_type") not in {None, log["mode"]}:
            blockers.append("cp2k_input_output_run_type_conflict")
        if engine == "qe" and any(
            PurePosixPath(metadata["pseudopotentials"].get(label, "")).name != name
            for label, name in log["reported_pseudopotential_filenames"].items()
        ):
            blockers.append("qe_input_output_pseudopotential_name_conflict")
        if (
            engine == "qe"
            and not log["excerpt_only"]
            and len(log["reported_pseudopotential_filenames"]) != len(metadata["pseudopotentials"])
        ):
            blockers.append("qe_output_pseudopotential_evidence_incomplete")
    if _fingerprint(input_path) != input_stamp or any(
        _fingerprint(path) != records[str(path)][1] for path in dependencies.values()
    ):
        raise ValueError("engine input or mapped artifacts changed during inspection")
    return dict(
        status="blocked" if blockers else "ok",
        blockers=blockers,
        engine=engine,
        input=metadata,
        input_artifact=input_receipt,
        mapped_artifacts={name: records[str(path)][0] for name, path in sorted(dependencies.items())},
        missing_artifact_references=missing,
        expected_version=expected_version,
        log=log,
        artifact_identity_basis="digests_of_explicit_local_copies_native_log_names_only",
        evidence_scope="input_and_log_inspection_without_execution",
    )
