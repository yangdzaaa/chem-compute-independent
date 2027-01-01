"""Native Gaussian project actions sharing the project input checks and parser."""

from __future__ import annotations

import hashlib
import os
import re
import sys
from pathlib import Path
from typing import Any, ClassVar

from chem_compute_core.project_engine import NativeProjectEngine, project_source, resource_blockers
from chem_compute_core.project_structure_io import read_xyz_structure
from chem_compute_core.runtime_support import quote_linux

from chem_compute_gaussian import toolkit
from chem_compute_gaussian.input_validation import (
    _input_checks,
    render_gaussian_batch_sbatch,
    slurm_memory,
)
from chem_compute_gaussian.recovery_geometry import RecoveryGeometry
from chem_compute_gaussian.workbench_adapter import GaussianWorkbenchAdapter


class GaussianProjectEngine(NativeProjectEngine):
    engine_id = "gaussian"
    adapter_version = "chem.compute.gaussian.native-project.v5"
    analysis_version = "gaussian.toolkit.native.v11"
    analysis_reads_bytes = True
    capabilities: ClassVar[dict[str, Any]] = {
        "input_mode": "existing_cartesian_or_checkpoint_gjf_com",
        "supported_task_families": ["single_point", "optimization", "frequency", "opt_freq", "irc"],
        "recovery_modes": ["original", "final_geometry"],
        "limitations": ["The existing project audit requires explicit Cartesian geometry and matching Link0 resources.",
            "Single-job restart requires explicit task-local old and new checkpoint names.",
            "Link1 supports matching per-step resources and one in-job checkpoint named after the input stem.",
            "Registration does not confirm a configured Gaussian executable or scientific qualification."],
    }

    def sources(self, arguments: Any) -> Any:
        selected = arguments.get("input_path") or arguments.get("input_file")
        if not selected:
            raise ValueError("gaussian_input_file_required")
        path = project_source(arguments, selected)
        if path.suffix.lower() not in {".gjf", ".com"}:
            raise ValueError("gaussian_input_gjf_or_com_required")
        sources = {path.name: path}
        old = self._old_checkpoint(path.read_text(encoding="utf-8"))
        if old:
            previous = project_source(arguments, str(path.parent / old))
            if previous.is_file():
                sources[old] = previous
        for value in arguments.get("input_paths") or []:
            child = project_source(arguments, value)
            if child.name in sources and child != sources[child.name]:
                raise ValueError("input_basename_conflict")
            sources[child.name] = child
        return sources

    @staticmethod
    def _old_checkpoint(text: str) -> str | None:
        names: list[str] = re.findall(r"^[ \t]*%oldchk\s*=\s*([^\r\n]+)", text, re.I | re.M)
        if len(names) != 1 or not toolkit.checkpoint_basename(names[0].strip()):
            return None
        return names[0].strip()

    def check(self, contents: Any, arguments: Any) -> Any:
        names = [name for name in contents if Path(name).suffix.lower() in {".gjf", ".com"}]
        if len(names) != 1:
            raise ValueError("one_gaussian_input_file_required")
        name = names[0]
        text = contents[name].decode("utf-8")
        resources = resource_blockers(arguments)
        # Missing partition or walltime prevents a job script but does not
        # invalidate the supplied CPU and memory limits for local preflight.
        if {"resources_object_required", "explicit_ntasks_required", "explicit_memory_required"}.intersection(resources):
            audit = toolkit.audit_input_text({"text": text})
            blockers = list(audit.get("blockers") or [])
        else:
            audit, native_blockers, checkpoints = _input_checks(
                text, arguments["resources"], allow_checkpoint_input=True
            )
            blockers = list(native_blockers)
            if checkpoints:
                staged = {item.casefold() for item in contents}
                if any(checkpoint.casefold() in staged for checkpoint in checkpoints):
                    blockers.append("gaussian_new_checkpoint_conflicts_with_staged_file")
                if len(checkpoints) == 1 and toolkit.checkpoint_basename(checkpoints[0]):
                    audit["checkpoint_output"] = checkpoints[0]
            if audit.get("link1_steps") and checkpoints and checkpoints != [Path(name).stem + ".chk"]:
                blockers.append("gaussian_link1_checkpoint_must_match_input_stem")
            old = self._old_checkpoint(text)
            if old:
                audit["checkpoint_source"] = old
                if not contents.get(old):
                    blockers.append("gaussian_old_checkpoint_missing_or_empty:" + old)
                else:
                    audit["checkpoint_source_sha256"] = hashlib.sha256(contents[old]).hexdigest()
                if checkpoints != [Path(name).stem + ".chk"]:
                    blockers.append("gaussian_new_checkpoint_must_match_input_stem")
        requested = arguments.get("resources")
        if isinstance(requested, dict) and requested.get("nodes", 1) != 1:
            resources.append("gaussian_requires_one_explicit_node")
        blockers = list(dict.fromkeys(blockers))
        if blockers:
            audit.update(status="BLOCK", blockers=blockers)
        script = (
            self.script({**arguments, "input_file": name})
            if not resources and arguments.get("remote_workdir")
            else None
        )
        return {"blockers": blockers, "warnings": audit.get("warnings", []),
                "can_submit": not blockers and not resources, "configuration_blockers": resources,
                "input_file": name, "input_audit": audit, "engine_adapter_version": self.adapter_version,
                "slurm_script_sha256": hashlib.sha256(script.encode()).hexdigest() if script else None}

    def script(self, arguments: Any) -> Any:
        resources = arguments["resources"]
        name = Path(arguments["input_file"]).name
        module = str(arguments.get("module") or os.environ.get("CHEM_COMPUTE_GAUSSIAN_MODULE") or "")
        executable = str(arguments.get("executable") or os.environ.get("CHEM_COMPUTE_GAUSSIAN_EXECUTABLE") or "g16")
        script = render_gaussian_batch_sbatch(task_name=Path(name).stem, input_file=name,
            partition=resources["partition"], node=None, cpus=resources["ntasks"],
            mem=slurm_memory(str(resources["mem"])), scratch_root=arguments["remote_workdir"] + "/.scratch",
            exclusive=resources.get("exclusive") is True, walltime=resources["walltime"],
            job_name=arguments.get("job_name"))
        script = script.replace("set -euo pipefail\n", "set -euo pipefail\nset -o noclobber\n" +
                                ("module load " + quote_linux(module) + "\n" if module else ""))
        script = script.replace("\ng16 <", "\n" + quote_linux(executable) + " <")
        return script

    def output_names(self, arguments: Any) -> Any:
        stem = Path(arguments.get("input_file") or "input.gjf").stem
        plan = arguments.get("_project_preparation_plan") or {}
        audit = (plan.get("check") or {}).get("input_audit") or {}
        checkpoint = audit.get("checkpoint_output")
        if not isinstance(checkpoint, str) or not toolkit.checkpoint_basename(checkpoint):
            checkpoint = stem + ".chk"
        return [stem + ".log", checkpoint, stem + ".fchk", *self.log_names(arguments)[1:]]

    def log_names(self, arguments: Any) -> Any:
        stem = Path(arguments.get("input_file") or "input.gjf").stem
        ids = arguments.get("job_ids") or [arguments.get("job_id")]
        # The native sbatch script writes <stem>.%j.{out,err}. Only the
        # scheduler receipt can identify this invocation's diagnostic files.
        if (
            arguments.get("backend") == "remote" and isinstance(ids, list)
            and len(ids) == 1 and re.fullmatch(r"[0-9]+", str(ids[0]))
        ):
            return [stem + ".log", f"{stem}.{ids[0]}.out", f"{stem}.{ids[0]}.err"]
        return [stem + ".log", "stdout", "stderr"]

    def recovery_artifact_name(self, arguments: Any) -> Any:
        return self.output_names(arguments)[0]

    def final_geometry_inputs(
        self, inputs: Any, output: Any, arguments: Any, *, recovery_report: dict[str, Any] | None = None,
    ) -> Any:
        name = Path(str(arguments["input_file"])).name
        adapter = GaussianWorkbenchAdapter()
        original = adapter.read_structure(name, inputs[name])
        if original["blockers"]:
            raise ValueError("gaussian_final_geometry_original_input_not_editable:" + ",".join(original["blockers"]))
        if original["metadata"]["link1_count"]:
            raise ValueError("gaussian_final_geometry_link1_requires_specialized_route")
        recovery = RecoveryGeometry(original)
        parsed = toolkit.parse_gaussian_file(
            {"path": str(output), "python": sys.executable, "use_cclib": True},
            recovery_geometry=recovery,
        )["parsed"]
        if parsed.get("results_after_termination"):
            raise ValueError("ambiguous_restart_after_termination")
        geometry = (parsed.get("cclib") or {}).get("geometry_xyz")
        if parsed.get("cclib_status", {}).get("status") != "ok" or not geometry or parsed.get("source_unchanged") is False:
            raise ValueError("gaussian_complete_final_geometry_unavailable")
        observed = read_xyz_structure(self.engine_id, "final.xyz", geometry.encode("utf-8"))
        if observed["blockers"] or observed["symbols"] != original["symbols"]:
            raise ValueError("gaussian_final_geometry_site_mapping_mismatch")
        for key, field in (("charge", "charge"), ("mult", "multiplicity")):
            value = parsed["cclib"].get(key)
            if value is not None and (type(value) is not int or value != original["metadata"][field]):
                raise ValueError("gaussian_final_geometry_" + field + "_mismatch")
        route = " ".join(toolkit.route_keywords(original["metadata"]["route"]).split()).casefold()
        interrupted = (
            not parsed["optimization_completed"] and not parsed["normal_termination"]
            and parsed["log_scope"]["segment_count"] == 1 and re.search(r"\bopt\b", route)
        )
        trial = None
        if interrupted:
            printed = [" ".join(item["route_line"].split()).casefold() for item in parsed["route_history"]]
            if printed != [route] or parsed["route_history_truncated"]:
                raise ValueError("gaussian_recovery_optimization_route_mismatch")
            if re.search(r"\b(?:scan|qst2|qst3|irc|oniom)\b", route):
                raise ValueError("gaussian_interrupted_optimization_requires_specialized_route")
            if parsed["cclib"]["geometry_steps"] > parsed["geometry_convergence"]["table_count"]:
                previous = parsed["cclib"].get("optimizer_xyz")
                if not previous:
                    raise ValueError("gaussian_recovery_no_complete_optimization_step")
                trial = observed["positions"]
                observed = read_xyz_structure(self.engine_id, "optimizer.xyz", previous.encode("utf-8"))
                if observed["blockers"] or observed["symbols"] != original["symbols"]:
                    raise ValueError("gaussian_final_geometry_site_mapping_mismatch")
        report = recovery.verify(observed["positions"], interrupted=parsed if interrupted else None, trial=trial)
        if report and recovery_report is not None:
            recovery_report.update(report, charge=original["metadata"]["charge"],
                                   multiplicity=original["metadata"]["multiplicity"],
                                   route=original["metadata"]["route"])
        # cclib's complete XYZ is used here. The summary's last_atomcoords is
        # intentionally unsuitable because it contains at most twenty atoms.
        observed["site_ids"] = original["site_ids"]
        return {**inputs, name: adapter.write_structure(name, inputs[name], observed)}

    def progress(self, logs: Any, arguments: Any) -> Any:
        name = self.output_names(arguments)[0]
        item: dict[str, Any] = next((item for item in logs if item["name"] == name), {})
        parsed = toolkit.parse_gaussian_text(item.get("text", ""), source=name)
        return {"status": "observed" if item.get("status") == "observed" else "unavailable",
                "percentage": None, "parsed": parsed, "source_file": {
                    key: item[key] for key in ("name", "tail_sha256", "mtime_ns", "truncated") if key in item}}

    def parse(self, workdir: Path, arguments: Any) -> Any:
        name = self.output_names(arguments)[0]
        parsed = toolkit.parse_gaussian_file({"path": str(workdir / name),
            "python": sys.executable, "use_cclib": True, "include_cclib_arrays": True,
            "_source_bytes": (arguments.get("_analysis_bytes") or {}).get(name)})
        geometry = (parsed.get("parsed") or {}).get("cclib", {}).get("geometry_xyz")
        return {"status": "analyzed", "result": parsed, "details": {"analysis": parsed},
                "analysis_result": parsed.get("parsed") or {},
                "structure_preview_unavailable": not bool(geometry),
                "visualization_structures": [{"role": "observed", "format": "xyz", "source_name": name,
                                               "data": geometry}] if geometry else [],
                "output_parsed": True, "parser_contract": self.analysis_version,
                "warnings": parsed.get("parsed", {}).get("warnings", [])}
