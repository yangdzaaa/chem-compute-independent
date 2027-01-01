"""ORCA scientific adapter over the shared project execution port."""

from __future__ import annotations

import hashlib
import math
import os
import re
from pathlib import Path
from typing import Any, ClassVar

from chem_compute_core.project_engine import NativeProjectEngine, project_source, resource_blockers
from chem_compute_core.project_structure_io import read_xyz_structure, write_xyz_structure
from chem_compute_core.runtime_support import quote_linux

from chem_compute_orca.electronic_methods import RUN_ERROR
from chem_compute_orca.inputs import (
    angstrom_per_unit,
    audit_input,
    geometry_blockers,
    inspect_input,
)
from chem_compute_orca.results import (
    OPTIMIZATION_CONVERGED,
    OPTIMIZATION_FAILURE,
    PARSER_CONTRACT,
    assess_output,
    complete_coordinates,
    current_segment,
    input_binding,
    parse_output,
    termination_evidence,
    valid_atom_numbers,
)
from chem_compute_orca.workbench_adapter import OrcaWorkbenchAdapter

_IRC_OUTPUT_SUFFIXES = (
    "_IRC_F.xyz", "_IRC_B.xyz", "_IRC_F_trj.xyz", "_IRC_B_trj.xyz", "_IRC_Full_trj.xyz",
)


def _external_geometry(container: dict[str, Any], content: bytes) -> dict[str, Any]:
    geometry = read_xyz_structure("orca", container["geometry_source"], content)
    factor = angstrom_per_unit(container["input_length_unit"])
    if factor != 1:
        geometry["positions"] = [[v * factor for v in row] for row in geometry["positions"]]
    return geometry


def _partial_table(tail: str, symbols: list[str]) -> int | None:
    """Recognize only a cut at EOF, not a damaged row or a second section."""
    from .inputs import NUMBER, printed_number

    lines = tail.splitlines()
    if len(lines) < 2 or not re.fullmatch(r"-{3,}", lines[1].strip()):
        return None
    rows = lines[2:]
    if not rows or len(rows) > len(symbols):
        return None
    for index, line in enumerate(rows):
        fields = line.split()
        if not fields or fields[0].capitalize() != symbols[index]:
            return None
        if any(not re.fullmatch(NUMBER, v) or not math.isfinite(printed_number(v)) for v in fields[1:]):
            return None
        if len(fields) != 4:
            if len(fields) < 4 and index == len(rows) - 1 and not tail.endswith(("\n", "\r")):
                return index
            return None
    return len(rows) if len(rows) < len(symbols) else None


def _trial_source(
    raw: bytes, parsed: dict[str, Any], output: Path, symbols: list[str],
) -> tuple[str, dict[str, Any], dict[str, Any] | None]:
    from .irc import ANGSTROM_TABLE

    if hashlib.sha256(raw).hexdigest() != parsed.get("source_sha256"):
        raise ValueError("orca_recovery_log_revision_mismatch")
    text = raw.decode("utf-8", errors="replace")
    headers = list(ANGSTROM_TABLE.finditer(text))
    if (len(headers) < 2 or len(headers) == len(parsed["cclib"].get("data", {}).get("atomcoords", []))
            or parsed.get("foreign_engine_output") or parsed.get("normal_termination")):
        return text, parsed, None
    last = headers[-1]
    count = _partial_table(text[last.end():], symbols)
    if count is None:
        return text, parsed, None
    prefix = text[:last.start()]
    if parsed["cclib"]["status"] != "ok":
        # A row interrupted midway can prevent cclib from returning ANY
        # trajectory. Replace only its enrichment, keeping the full-file
        # state, job boundaries, revision and termination evidence.
        suffix = text[last.start():].encode()
        if not raw.endswith(suffix):
            raise ValueError("orca_recovery_frame_sequence_unverified")
        bounded = parse_output(output, raw=raw[:-len(suffix)])
        if not bounded["source_unchanged"] or bounded.get("normal_termination"):
            raise ValueError("orca_recovery_frame_sequence_unverified")
        if bounded["current_segment"]["segment_count"] != 1:
            raise ValueError("orca_final_geometry_requires_single_job_output")
        parsed = {**parsed, "cclib": bounded["cclib"]}
    excluded = dict(geometry_line=prefix.count("\n") + 1, complete_rows=count, expected_rows=len(symbols),
                    reason="incomplete_cartesian_table_at_eof")
    return prefix, parsed, excluded


def _evaluated_trial(text: str, parsed: dict[str, Any]) -> dict[str, Any]:
    """Match each energy to the printed frame in the same SCF interval."""
    from .irc import ANGSTROM_TABLE, printed_frame
    from .results import final_energy_records

    data = parsed["cclib"]["data"]
    frames = data["atomcoords"]
    headers = list(ANGSTROM_TABLE.finditer(text))
    if len(headers) != len(frames):
        raise ValueError("orca_recovery_frame_sequence_unverified")
    failed = re.compile(r"(?i)\bSCF (?:(?:HAS )?NOT CONVERGED|DID NOT CONVERGE|FAILED)\b")
    converged = re.compile(r"(?i)\bSCF CONVERGED AFTER\b")
    excluded_last: dict[str, Any] | None = None
    for index in reversed(range(len(headers))):
        header = headers[index]
        stop = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        section = text[header.end():stop]
        try:
            numbers, positions = printed_frame(text, "recovery", header.end(), stop)
        except (ValueError, KeyError) as exc:
            raise ValueError("orca_recovery_frame_sequence_unverified") from exc
        if numbers != data["atomnos"] or positions != frames[index]:
            raise ValueError("orca_recovery_frame_sequence_unverified")
        records = list(final_energy_records(section))
        marker = list(converged.finditer(section))
        if failed.search(section):
            reason = "scf_not_converged"
        elif len(records) != 1 or records[0][1] is None:
            reason = "single_final_energy_unverified"
        elif len(marker) != 1 or marker[0].start() > section.find("FINAL SINGLE POINT ENERGY"):
            reason = "scf_convergence_unverified"
        else:
            start_line = text.count("\n", 0, header.start()) + 1
            return dict(
                selection="last_scf_evaluated_trial_not_stationary", frame_index=index, frame_count=len(frames),
                segment_index=parsed["current_segment"]["segment_index"], source_sha256=parsed["source_sha256"],
                geometry_line=start_line, energy_line=start_line + section.count("\n", 0, records[0][0]),
                energy_hartree=records[0][1], discarded_frame_count=len(headers) - index - 1,
                excluded_last_frame=excluded_last, optimization_converged=False,
                normal_termination=parsed["normal_termination"], readback_verified=False,
            )
        if excluded_last is None:
            excluded_last = dict(frame_index=index, reason=reason)
    raise ValueError("orca_recovery_no_scf_evaluated_geometry")


def memory_mb(value: str) -> int | float:
    match = re.fullmatch(r"(\d+)([KMGT])B?", value, re.I)
    if not match or not int(match[1]):
        raise ValueError("explicit_memory_required")
    amount, unit = int(match[1]), match[2].upper()
    return amount / 1024 if unit == "K" else amount * {"M": 1, "G": 1024, "T": 1048576}[unit]


class OrcaProjectEngine(NativeProjectEngine):
    engine_id = "orca"
    adapter_version = "chem.compute.orca.native-project.v4"
    analysis_version = PARSER_CONTRACT
    analysis_reads_bytes = True
    analysis_input_files = None
    capabilities: ClassVar[dict[str, Any]] = {
        "input_mode": "existing_inp_cartesian_xyz_or_xyzfile",
        "supported_task_families": [
            "single_point",
            "optimization",
            "frequency",
            "opt_freq",
            "transition_state",
            "relaxed_scan",
            "irc",
            "nmr",
            "tddft",
        ],
        "recovery_modes": ["original", "final_geometry"],
        "limitations": [
            "One molecular job per task; compound and specialized workflows need separate adapters.",
            "Executable, version and method availability must be verified on the selected site.",
            "Printed km/mol IR columns are required; transition dipole squares are kept distinct.",
            "OptTS mode identity and IRC endpoints need review. Scan checks require one uniform grid.",
        ],
    }

    def sources(self, arguments: dict[str, Any]) -> dict[str, Path]:
        selected = arguments.get("input_path") or arguments.get("input_file")
        if not selected:
            raise ValueError("orca_input_file_required")
        path = project_source(arguments, selected)
        if path.suffix.lower() != ".inp":
            raise ValueError("orca_inp_required")
        sources = {path.name: path}
        for name in audit_input(path.read_text(encoding="utf-8"))["dependencies"]:
            if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", name):
                raise ValueError("orca_dependency_requires_same_directory_basename:" + name)
            sources[name] = path.parent / name
        for value in arguments.get("input_paths") or []:
            child = project_source(arguments, value)
            if child.name in sources and child != sources[child.name]:
                raise ValueError("input_basename_conflict")
            sources[child.name] = child
        return sources

    def check(self, contents: dict[str, bytes], arguments: dict[str, Any]) -> dict[str, Any]:
        names = [name for name in contents if Path(name).suffix.lower() == ".inp"]
        if len(names) != 1:
            raise ValueError("one_orca_input_file_required")
        name = names[0]
        text = contents[name].decode("utf-8")
        audit = audit_input(text)
        blockers = audit["blockers"].copy()
        configuration = resource_blockers(arguments)
        resources = arguments.get("resources")
        if not isinstance(resources, dict):
            resources = {}
        warnings = []
        if resources.get("nodes", 1) != 1:
            configuration.append("orca_native_requires_one_node")
        if audit["nprocs"] != resources.get("ntasks"):
            blockers.append("orca_nprocs_resource_mismatch")
        if audit["maxcore_mb"] is None or audit["maxcore_mb"] < 1:
            blockers.append("orca_explicit_maxcore_mb_required")
        elif "mem" in resources and "explicit_memory_required" not in configuration:
            total = audit["maxcore_mb"] * audit["nprocs"]
            available = memory_mb(resources["mem"])
            if total > available:
                blockers.append("orca_maxcore_exceeds_allocated_memory")
            elif total > available * 0.75:
                warnings.append("orca_maxcore_above_75_percent_of_allocation")
        for dependency in audit["dependencies"]:
            if dependency not in contents:
                blockers.append("orca_input_dependency_missing:" + dependency)
            elif not contents[dependency]:
                blockers.append("orca_input_dependency_empty:" + dependency)
            elif dependency == audit["geometry_source"]:
                geometry = _external_geometry(audit, contents[dependency])
                if audit["input_length_unit"] == "bohr":
                    warnings.append("orca_xyzfile_interpreted_in_bohr")
                blockers.extend(geometry["blockers"])
                if not geometry["blockers"]:
                    atoms = list(zip(geometry["symbols"], geometry["positions"], strict=True))
                    blockers.extend(
                        geometry_blockers(atoms, audit["charge"], audit["multiplicity"])
                    )
                    audit["atom_count"] = len(atoms)
                    if audit["constraints_requested"] or audit["scan_requested"]:
                        checked = inspect_input(text, external_atom_count=len(atoms))
                        blockers.extend(checked["blockers"])
                        audit["blockers"] = list(dict.fromkeys(audit["blockers"] + checked["blockers"]))
        base = re.search(r'(?im)^\s*%base\s+"?([^"\s]+)"?', text)
        if base and base[1] != Path(name).stem:
            blockers.append("orca_base_must_match_input_stem")
        staged_names = {dependency.casefold() for dependency in contents}
        for output in self._outputs(Path(name).stem, audit):
            if output.casefold() in staged_names:
                blockers.append("orca_restart_dependency_conflicts_with_output:" + output)
        script = self.script({**arguments, "input_file": name}) if not configuration else None
        return {
            "blockers": list(dict.fromkeys(blockers)),
            "warnings": warnings,
            "can_submit": not blockers and not configuration,
            "configuration_blockers": configuration,
            "input_file": name,
            "input_audit": audit,
            "engine_adapter_version": self.adapter_version,
            "slurm_script_sha256": hashlib.sha256(script.encode()).hexdigest() if script else None,
        }

    def script(self, arguments: dict[str, Any]) -> str:
        resources = arguments["resources"]
        memory = resources["mem"].upper().removesuffix("B")
        megabytes = memory_mb(memory)
        if not memory.endswith("K"):
            memory = f"{megabytes}M"
        name = Path(arguments["input_file"]).name
        module = str(arguments.get("module") or os.environ.get("CHEM_COMPUTE_ORCA_MODULE") or "")
        executable = str(
            arguments.get("executable") or os.environ.get("CHEM_COMPUTE_ORCA_EXECUTABLE") or "orca"
        )
        if not re.fullmatch(r"[A-Za-z0-9_./+-]+", executable) or (
            module and not re.fullmatch(r"[A-Za-z0-9_./+-]+", module)
        ):
            raise ValueError("invalid_orca_executable_or_module")
        return "\n".join(
            [
                "#!/bin/bash",
                f"#SBATCH --job-name={arguments.get('job_name') or Path(name).stem}",
                f"#SBATCH --partition={resources['partition']}",
                "#SBATCH --nodes=1",
                f"#SBATCH --ntasks={resources['ntasks']}",
                "#SBATCH --cpus-per-task=1",
                f"#SBATCH --mem={memory}",
                *(["#SBATCH --exclusive"] if resources.get("exclusive") is True else []),
                f"#SBATCH --time={resources['walltime']}",
                "#SBATCH --output=stdout",
                "#SBATCH --error=stderr",
                "set -euo pipefail",
                "set -o noclobber",
                *(["module load " + quote_linux(module)] if module else []),
                "export OMP_NUM_THREADS=1",
                "export MKL_NUM_THREADS=1",
                "orca_executable=$(command -v -- " + quote_linux(executable) + ")",
                'orca_executable=$(readlink -f -- "$orca_executable")',
                'test -x "$orca_executable"',
                '"$orca_executable" '
                + quote_linux(name)
                + " > "
                + quote_linux(Path(name).stem + ".out"),
                "",
            ]
        )

    def output_names(self, arguments: dict[str, Any]) -> list[str]:
        stem = Path(arguments.get("input_file") or "input.inp").stem
        plan = arguments.get("_project_preparation_plan") or {}
        audit = (plan.get("check") or {}).get("input_audit") or {}
        return self._outputs(stem, audit)

    @staticmethod
    def _outputs(stem: str, audit: dict[str, Any]) -> list[str]:
        # Same-stem xyzfile is a common single-point input. Do not guard it
        # as an absent output or collect it as a newly generated geometry.
        static_xyz = (
            not audit.get("optimization_requested") and not audit.get("irc_requested")
            and str(audit.get("geometry_source") or "").casefold() == (stem + ".xyz").casefold()
        )
        return [
            stem + suffix
            for suffix in (
                ".out",
                ".xyz",
                ".trj",
                ".hess",
                ".gbw",
                ".engrad",
                "_trj.xyz",
                ".property.txt",
                ".opt",
                ".densities",
                ".densitiesinfo",
                ".carthess",
                ".bibtex",
                *_IRC_OUTPUT_SUFFIXES,
            )
            if suffix != ".xyz" or not static_xyz
        ] + ["stdout", "stderr"]

    def log_names(self, arguments: dict[str, Any]) -> list[str]:
        return [self.output_names(arguments)[0], "stdout", "stderr"]

    def recovery_artifact_name(self, arguments: dict[str, Any]) -> str:
        return self.output_names(arguments)[0]

    def progress(self, logs: list[dict[str, Any]], arguments: dict[str, Any]) -> dict[str, Any]:
        name = self.output_names(arguments)[0]
        item = next((entry for entry in logs if entry["name"] == name), {})
        text, _ = current_segment(str(item.get("text") or ""))
        normal, ambiguous = termination_evidence(text)
        error = ambiguous or bool(RUN_ERROR.search(text))
        phase = (
            "error"
            if error
            else "terminated"
            if normal
            else "frequencies"
            if "VIBRATIONAL FREQUENCIES" in text
            else "optimization"
            if "GEOMETRY OPTIMIZATION CYCLE" in text
            else "running"
        )
        return {
            "status": "observed" if item.get("status") == "observed" else "unavailable",
            "percentage": None,
            "phase": phase,
            "normal_termination_observed": normal,
            "optimization_convergence_observed": (
                OPTIMIZATION_CONVERGED in text and not OPTIMIZATION_FAILURE.search(text)
            ),
            "source_file": {
                key: item[key]
                for key in ("name", "tail_sha256", "mtime_ns", "truncated")
                if key in item
            },
        }

    def final_geometry_inputs(
        self, inputs: dict[str, bytes], output: Path, arguments: dict[str, Any], *,
        recovery_report: dict[str, Any] | None = None, source_bytes: bytes | None = None,
    ) -> dict[str, bytes]:
        name = Path(arguments["input_file"]).name
        parsed = parse_output(output)
        if parsed.get("current_segment", {}).get("segment_count", 1) != 1:
            raise ValueError("orca_final_geometry_requires_single_job_output")
        if parsed.get("results_after_termination"):
            raise ValueError("ambiguous_restart_after_termination")
        if not parsed["source_unchanged"]:
            raise ValueError("orca_complete_final_geometry_unavailable")
        from ase.data import chemical_symbols

        adapter = OrcaWorkbenchAdapter()
        container = inspect_input(inputs[name].decode("utf-8"))
        if container["irc_requested"] or container["scan_requested"]:
            raise ValueError("orca_path_recovery_requires_explicit_new_input")
        external = container["geometry_source"]
        geometry_name = external or name
        original = (
            _external_geometry(container, inputs[external])
            if external
            else adapter.read_structure(name, inputs[name])
        )
        trial_text, excluded = None, None
        interrupted = not parsed.get("optimization_converged") and (
            parsed.get("normal_termination") is False or parsed.get("optimization_failed") or parsed.get("error_markers")
        )
        if container["optimization_requested"] and (interrupted or parsed.get("scf_failure")):
            trial_text, parsed, excluded = _trial_source(
                source_bytes if source_bytes is not None else output.read_bytes(), parsed, output, original["symbols"]
            )
        data = parsed["cclib"].get("data", {})
        if not data.get("atomcoords"):
            raise ValueError("orca_complete_final_geometry_unavailable")
        binding = input_binding(parsed, container, original)
        if binding["blockers"]:
            raise ValueError(",".join(binding["blockers"]))
        if binding["status"] != "verified":
            raise ValueError("orca_final_geometry_input_binding_unverified")
        index = len(data["atomcoords"]) - 1
        if trial_text is not None:
            observed = _evaluated_trial(trial_text, parsed)
            if excluded:
                observed["excluded_partial_orientation"] = excluded
            index = observed["frame_index"]
            if recovery_report is not None:
                recovery_report.update(observed, keywords=container["keywords"], charge=container["charge"],
                                       multiplicity=container["multiplicity"],
                                       constraints_requested=container["constraints_requested"])
        if "frame_index" in arguments and (type(arguments["frame_index"]) is not int or arguments["frame_index"] != index):
            raise ValueError("orca_recovery_requested_frame_not_selected")
        positions = data["atomcoords"][index]
        if not complete_coordinates(positions, len(original["symbols"])):
            raise ValueError("orca_complete_final_geometry_unavailable")
        if external and container["input_length_unit"] == "bohr":
            factor = angstrom_per_unit(container["input_length_unit"])
            positions = [[v / factor for v in row] for row in positions]
        geometry = {
            **original,
            "positions": positions,
            "symbols": [chemical_symbols[n] for n in data["atomnos"]],
        }
        return {
            **inputs,
            geometry_name: (
                write_xyz_structure(self.engine_id, external, inputs[external], geometry)
                if external
                else adapter.write_structure(name, inputs[name], geometry)
            ),
        }

    def parse(self, workdir: Path, arguments: dict[str, Any]) -> dict[str, Any]:
        name = self.output_names(arguments)[0]
        contents: dict[str, bytes] = arguments.get("_analysis_bytes") or {}

        def read(path: Path) -> bytes:
            return contents[path.name] if path.name in contents else path.read_bytes()

        parsed = parse_output(workdir / name, raw=contents.get(name))
        input_path = workdir / Path(arguments["input_file"]).name
        input_text = read(input_path).decode("utf-8")
        audit = audit_input(input_text)
        parsed["quality"] = assess_output(parsed, audit)
        container = inspect_input(input_text)
        external = container["geometry_source"]
        geometry = (
            _external_geometry(container, read(workdir / external))
            if external
            else OrcaWorkbenchAdapter().read_structure(input_path.name, read(input_path))
        )
        binding = input_binding(parsed, audit, geometry)
        parsed["input_binding"] = binding
        parsed["quality"]["method_species_binding"] = binding["status"]
        if binding["blockers"]:
            parsed["quality"]["blockers"].extend(binding["blockers"])
            parsed["quality"]["status"] = "blocked"
        structures = []
        data = parsed["cclib"].get("data", {})
        if (isinstance(data.get("atomcoords"), list) and data["atomcoords"]
                and valid_atom_numbers(data.get("atomnos"))
                and complete_coordinates(data["atomcoords"][-1], len(data["atomnos"]))):
            from ase.data import chemical_symbols

            rows = [
                chemical_symbols[n] + " " + " ".join(map(str, position))
                for n, position in zip(data["atomnos"], data["atomcoords"][-1], strict=True)
            ]
            xyz = f"{len(rows)}\nORCA observed geometry\n" + "\n".join(rows) + "\n"
            structures.append(
                {"role": "observed", "format": "xyz", "source_name": name, "data": xyz}
            )
        return {
            "status": "analyzed",
            "result": {"parsed": parsed},
            "details": {"analysis": parsed},
            "analysis_result": parsed,
            "output_parsed": True,
            "parser_contract": PARSER_CONTRACT,
            "structure_preview_unavailable": not structures,
            "visualization_structures": structures,
            "warnings": parsed["warnings"],
        }
