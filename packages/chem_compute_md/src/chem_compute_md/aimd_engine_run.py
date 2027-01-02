"""Inspect literal engine input and bounded native-log evidence before AIMD recovery."""

import hashlib
import re
from pathlib import Path, PurePosixPath

from .aimd_cp2k_input import input_evidence as cp2k_input
from .aimd_cp2k_input import thermostat_matches
from .aimd_pwscf import _DYNAMICS, _START, _VERSION, KPointReview, record_smearing, smearing_review
from .aimd_pwscf import input_evidence as qe_input
from .aimd_trajectory import _fingerprint, _receipt
from .aimd_trajectory_logs import _CP_RUN_TYPE, _CP_STEP

_LOG_WINDOW = 256 * 1024
_CP2K_VERSION = re.compile(r"^\s*CP2K\|\s+version string:\s+CP2K version\s+(\S+)")
_CP2K_ENDED = re.compile(r"^(?:\*+\s+)*PROGRAM ENDED AT\s+\S")
_CP2K_THERMOSTAT = re.compile(
    r"^\s*THERMOSTAT\|\s+Type of thermostat\s+(.+?)\s*$", re.I
)
_QE_PSEUDO = re.compile(r"^\s*PseudoPot\.\s*#\s*\d+\s+for\s+(\S+)\s+read from file:\s*(.*)$")


def _log_windows(path, size):
    with path.open("rb") as handle:
        if size <= 2 * _LOG_WINDOW:
            windows = [handle.read(size)]
        else:
            head = handle.read(_LOG_WINDOW)
            handle.seek(size - _LOG_WINDOW)
            windows = [head, handle.read(_LOG_WINDOW)]
    return windows


def _lines(window):
    return window.rpartition(b"\n")[0].decode("utf-8").splitlines()


def _stream_lines(handle, digest):
    while raw := handle.readline(_LOG_WINDOW + 1):
        if len(raw) > _LOG_WINDOW:
            raise ValueError("engine stdout line exceeds the inspection limit")
        digest.update(raw)
        if raw.endswith(b"\n"):
            yield raw.decode("utf-8").rstrip("\r\n")


def _log_evidence(engine, head, tail=None, *, review=None):
    version = mode = last_step = pending_pseudo = thermostat_type = None
    version_count = 0
    error_seen = terminated = False
    optimization = "unverified"
    pseudos = {}
    checksums = {}
    printed = {}
    conflicts = set()
    for lines in (head,) if tail is None else (head, tail):
        pending_pseudo = last_pseudo = None
        if lines is tail:
            last_step = None
        for line in lines:
            signal = line.strip()
            if engine == "cp2k":
                if match := _CP2K_VERSION.match(line):
                    version, version_count = match[1], version_count + 1
                if match := _CP_RUN_TYPE.match(line):
                    mode = mode or match[1].upper()
                if match := _CP_STEP.match(line):
                    last_step = int(match[1])
                if match := _CP2K_THERMOSTAT.match(line):
                    thermostat_type = match[1].strip()
                error_seen |= "[ABORT]" in signal
                terminated |= bool(_CP2K_ENDED.match(signal))
                if "GEOMETRY OPTIMIZATION COMPLETED" in signal and signal.startswith("*"):
                    optimization = "converged"
                if "MAXIMUM NUMBER OF OPTIMIZATION STEPS REACHED" in signal and signal.startswith("*"):
                    optimization = "step_limit"
                continue
            if review is not None:
                review.record(line)
                if (last_pseudo and (digest := re.fullmatch(r"MD5 check sum:\s*([a-f0-9A-F]{32})", signal))
                        and checksums.setdefault(last_pseudo, digest[1].lower()) != digest[1].lower()):
                    conflicts.add(last_pseudo)
                last_pseudo = None
            record_smearing(line, printed)
            if _START.match(line):
                match = _VERSION.search(line)
                version, version_count = (match[1] if match else None), version_count + 1
            if match := _DYNAMICS.match(line):
                last_step = int(match[1])
            error_seen |= signal.startswith("Error in routine")
            terminated |= signal == "JOB DONE."
            if signal.startswith("bfgs converged in"):
                optimization = "converged"
            if signal.startswith("The maximum number of steps has been reached"):
                optimization = "step_limit"
            if match := _QE_PSEUDO.match(line):
                pending_pseudo, signal = match.groups()
            if pending_pseudo is not None and signal:
                name = PurePosixPath(signal).name
                if pseudos.setdefault(pending_pseudo, name) != name:
                    conflicts.add(pending_pseudo)
                last_pseudo = pending_pseudo
                pending_pseudo = None
    state = "termination_unknown"
    if version_count > 1:
        state = "multiple_run_headers"
    elif error_seen:
        state = "error_seen"
    elif terminated:
        state = "termination_seen"
    return dict(
        version=version if version_count == 1 else None,
        mode=mode,
        thermostat_type=thermostat_type,
        last_reported_tail_step=last_step,
        **({"reported_smearing": printed} if printed else {}),
        reported_pseudopotential_filenames=pseudos,
        **({"printed_md5": checksums, "kpoint_review": review.report()} if review is not None else {}),
        conflicting_pseudopotential_labels=sorted(conflicts),
        optimization_termination=optimization,
        state=state,
        exit_code=None,
        geometry_or_scf_pairing="requires_trajectory_ingest",
    )


def _log(engine, path, log_mode, *, review=None):
    stamp = _fingerprint(path)
    size = stamp[2]
    if log_mode == "full":
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            result = _log_evidence(engine, _stream_lines(handle, digest), review=review)
            bytes_read = handle.tell()
        excerpt_hashes, whole_hash = [], digest.hexdigest()
    else:
        windows = _log_windows(path, size)
        if len(windows) == 1:
            result = _log_evidence(engine, _lines(windows[0]), review=review)
        else:
            result = _log_evidence(engine, _lines(windows[0]), _lines(windows[1].partition(b"\n")[2]))
        bytes_read = sum(map(len, windows))
        excerpt_hashes = [hashlib.sha256(window).hexdigest() for window in windows]
        whole_hash = excerpt_hashes[0] if len(windows) == 1 else None
    if _fingerprint(path) != stamp:
        raise ValueError("engine stdout changed during inspection; retry after the current write")
    return result | dict(
        path=str(path),
        file_bytes=size,
        bytes_read=bytes_read,
        excerpt_only=whole_hash is None,
        excerpt_sha256=excerpt_hashes,
        whole_file_sha256=whole_hash,
    )


def _qe_xml_version(path, calculation, log):
    """Crosscheck native headers only on a corroborated run, not by filename or version."""
    from .aimd_pwscf import MAX_PW_IMAGES, MAX_PW_OUTPUT_BYTES
    from .aimd_qe_checkpoint import MAX_XML_BYTES, parse_qe_xml

    result = dict(
        check="unverified", xml_path=str(path), xml_source="general_info/creator[@NAME='PWSCF']/@VERSION",
        stdout_source="Program PWSCF v. header", stdout_version=log["version"] if log else None,
        scope="Native version observations only. Not executable identity, receipt integrity or convergence.",
    )
    stamp = _fingerprint(path)
    with path.open("rb") as handle:
        raw = handle.read(MAX_XML_BYTES + 1)
    if _fingerprint(path) != stamp or len(raw) != stamp[2] or len(raw) > MAX_XML_BYTES:
        return result | dict(reason="xml_changed_or_over_limit")
    result["xml_sha256"] = hashlib.sha256(raw).hexdigest()
    try:
        # QEXSD 20.04.20 uses status even for relax; never treat it as a process exit code.
        root, _ = parse_qe_xml(raw, single_point=True)
    except ValueError:
        return result | dict(reason="incomplete_or_unsupported_xml")
    creators = root.findall("general_info/creator")
    if (len(creators) != 1 or creators[0].get("NAME") != "PWSCF"
            or not re.fullmatch(r"[a-zA-Z0-9_.+-]{1,64}", creators[0].get("VERSION", "").strip())):
        return result | dict(reason="no_unique_pwscf_creator")
    result["xml_version"] = creators[0].get("VERSION").strip()
    if not log:
        return result | dict(reason="xml_only")
    if (log["state"] != "termination_seen" or not log["version"] or log["excerpt_only"]
            or log["file_bytes"] > MAX_PW_OUTPUT_BYTES):
        return result | dict(reason="requires_one_complete_bounded_stdout")
    if root.findtext("input/control_variables/calculation", "").strip() != calculation:
        return result | dict(reason="calculation_not_matched")
    # Re-use the stdout digest. Only the bounded, opt-in comparison needs a second pass.
    with Path(log["path"]).open("rb") as handle:
        data = handle.read(MAX_PW_OUTPUT_BYTES + 1)
    if hashlib.sha256(data).hexdigest() != log["whole_file_sha256"]:
        raise ValueError("engine stdout changed during XML inspection")
    text = data.decode("utf-8")
    endings = re.findall(r"(?m)^ *This run was terminated on: *(.+)$", text)
    created = root.findall("general_info/created")
    if len(endings) != 1 or len(created) != 1 or "".join(endings[0].split()) != "".join(
        (created[0].get("TIME", "") + created[0].get("DATE", "")).split()
    ):
        return result | dict(reason="termination_stamp_not_matched")
    # PWscf prints eight decimals in Ry. For relax, XML output may be the next
    # trial geometry, so compare the evaluated steps, not the final output block.
    printed = re.findall(r"(?m)^ *! +total energy += +([-+0-9.]+) +Ry *\r?$", text)
    frames = root.findall("output" if calculation == "scf" else "step")
    try:
        matched = (0 < len(printed) == len(frames) <= MAX_PW_IMAGES and
                   root.get("Units") == "Hartree atomic units" and all(
                       abs(float(value) - 2 * float(frame.findtext("total_energy/etot", ""))) <= 5.1e-9
                       for value, frame in zip(printed, frames, strict=True)))
    except ValueError:
        matched = False
    if not matched:
        return result | dict(reason="energy_trace_not_matched")
    return result | dict(check="matched" if log["version"] == result["xml_version"] else "conflict",
                         pairing="calculation_termination_stamp_and_energy_trace", evaluated_steps=len(frames))


def inspect_engine_run(engine, input_path, output_path, dependencies, expected_version, *,
                       log_mode="excerpt", qe_xml_path=None):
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
    review = KPointReview(metadata.get("kpoints")) if engine == "qe" and metadata["calculation"] == "scf" else None
    log = _log(engine, output_path, log_mode, review=review) if output_path is not None else None
    if expected_version is not None and (log is None or log["version"] != expected_version):
        blockers.append("engine_version_unverified_or_conflicting")
    if log is not None and log["version"] is None and "engine_version_unverified_or_conflicting" not in blockers:
        blockers.append("engine_version_unverified_or_conflicting")
    if log is not None:
        optimization = (
            metadata.get("run_type") in {"GEO_OPT", "CELL_OPT"} if engine == "cp2k"
            else metadata.get("calculation") in {"relax", "vc-relax"}
        )
        if not optimization:
            log["optimization_termination"] = "not_applicable"
        if log["excerpt_only"]:
            blockers.append("engine_log_middle_not_inspected")
        if log["state"] in {"multiple_run_headers", "error_seen"}:
            blockers.append(f"engine_log_{log['state']}")
        if engine == "cp2k" and log["mode"] and metadata.get("run_type") not in {None, log["mode"]}:
            blockers.append("cp2k_input_output_run_type_conflict")
        if engine == "cp2k":
            thermostat = metadata.get("sampling_declarations", {}).get("thermostat", {})
            if thermostat_matches(thermostat.get("kind"), log["thermostat_type"]) is False:
                blockers.append("cp2k_input_output_thermostat_conflict")
        if engine == "qe":
            if review is not None:
                grid = log.setdefault("kpoint_review", review.report())
                if grid["check"] == "off_grid":
                    blockers.append("qe_input_output_kpoint_conflict")
                checks = {}
                for label, filename in metadata["pseudopotentials"].items():
                    printed = log.get("printed_md5", {}).get(label)
                    checks[label] = "unverified"
                    if printed and filename in dependencies:
                        # Native PWscf identity evidence, not a replacement for SHA-256 receipts.
                        with dependencies[filename].open("rb") as stream:
                            actual = hashlib.file_digest(stream, lambda: hashlib.md5(usedforsecurity=False))
                        checks[label] = "matched" if actual.hexdigest() == printed else "conflict"
                log["qe_pseudopotential_checks"] = checks
                if "conflict" in checks.values():
                    blockers.append("qe_input_output_pseudopotential_digest_conflict")
            log.update(smearing_review(metadata, log.pop("reported_smearing", {})))
            if log.get("qe_smearing", {}).get("check") == "conflict":
                blockers.append("qe_input_output_smearing_conflict")
        if engine == "qe" and (
            log["conflicting_pseudopotential_labels"]
            or any(
                PurePosixPath(metadata["pseudopotentials"].get(label, "")).name != name
                for label, name in log["reported_pseudopotential_filenames"].items()
            )
        ):
            blockers.append("qe_input_output_pseudopotential_name_conflict")
        if (
            engine == "qe"
            and not log["excerpt_only"]
            and len(log["reported_pseudopotential_filenames"]) != len(metadata["pseudopotentials"])
        ):
            blockers.append("qe_output_pseudopotential_evidence_incomplete")
    extra = {}
    if qe_xml_path is not None:
        if engine != "qe":
            raise ValueError("qe_xml_path is only for QE inspection")
        versions = _qe_xml_version(qe_xml_path, metadata["calculation"], log)
        extra["qe_version_review"] = versions
        if versions["check"] != "matched":
            blockers.append("qe_xml_version_" + versions["check"])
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
        artifact_identity_basis=(
            "explicit_local_copies_and_available_native_MD5" if review is not None and log and log.get("printed_md5")
            else "digests_of_explicit_local_copies_native_log_names_only"
        ),
        evidence_scope="input_and_log_inspection_without_execution",
        **extra,
    )


def qe_upf_review(segment):
    """Replay native inspection on the explicit copies inside the segment fingerprint guard."""
    inspection = inspect_engine_run(
        "qe", segment.input_path, segment.path, segment.qe_upf_paths, None, log_mode="full"
    )
    log = inspection["log"]
    names = inspection["input"]["pseudopotentials"]
    checks = log.get("qe_pseudopotential_checks", {})
    species = {
        label: checks.get(label, "unverified") if name in segment.qe_upf_paths else "unbound"
        for label, name in names.items()
    }
    conflicts = [item for item in inspection["blockers"] if item.startswith("qe_input_output_pseudopotential_")]
    matched = species and all(value == "matched" for value in species.values())
    return dict(
        check="conflict" if conflicts else "matched" if matched else "unverified",
        by_species=species,
        conflicts=conflicts,
        declared=names,
        reported=log["reported_pseudopotential_filenames"],
        printed_md5=log.get("printed_md5", {}),
    )
