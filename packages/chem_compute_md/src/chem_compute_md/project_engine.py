"""Ordinary project preparation and submission for supported MD workflows."""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

from chem_compute_core.project_engine import NativeProjectEngine, project_source, resource_blockers
from chem_compute_core.project_runtime_ports import project_runtime_scope

from chem_compute_md import gromacs_runtime
from chem_compute_md.stage_chain import stage_plan as build_stages

stage_plan: Callable[[dict[str, Any], str, str], dict[str, Any]] = build_stages


def _pipeline(arguments: Any) -> dict[str, Any] | None:
    source = (arguments.get("parameters") or {}).get("gromacs_pipeline")
    if source is None:
        return None
    return {
        **source,
        **{key: Path(source[key]).name for key in ("coordinate", "topology")},
    }


def _workflow(pipeline: dict[str, Any]) -> dict[str, Any]:
    return stage_plan(
        {k: v for k, v in pipeline.items() if k not in {"coordinate", "topology"}},
        pipeline["coordinate"],
        pipeline["topology"],
    )


def _collection_pipeline(arguments: Any, pipeline: dict[str, Any]) -> dict[str, Any]:
    """Opt into the existing processed TOP without replacing prepared task parameters."""
    extra = arguments.get("collect_arguments") or {}
    if isinstance(extra, dict) and "collect_charge_profile" in extra:
        return dict(pipeline, collect_charge_profile=extra["collect_charge_profile"])
    return pipeline


def _pipeline_digest(pipeline: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(pipeline, sort_keys=True).encode()).hexdigest()


class MdProjectEngine(NativeProjectEngine):
    engine_id = "md"
    adapter_version = "chem.compute.md.prepared-tpr.v1"
    capabilities: ClassVar[dict[str, Any]] = {
        "input_mode": "prepared_tpr_or_staged_md_inputs",
        "supported_task_families": [
            "gromacs_prepared_run",
            "gromacs_staged_pipeline",
            "lammps_linear_deck",
            "existing_energy_msd_rdf_analysis",
        ],
        "limitations": [
            "Requires supplied coordinates, force-field inputs and explicit protocol parameters.",
            "Uses the existing bounded GROMACS project route; statistical qualification remains separate.",
            "The selected remote GROMACS module/executable must be configured and probed.",
        ],
    }

    def sources(self, arguments: Any) -> Any:
        if _pipeline(arguments):
            source = arguments["parameters"]["gromacs_pipeline"]
            files = [source[key] for key in ("coordinate", "topology")]
            files.extend(arguments.get("input_paths") or [])
            paths = [project_source(arguments, value) for value in files]
            if len({path.name for path in paths}) != len(paths):
                raise ValueError("gromacs_pipeline_input_basename_conflict")
            return {path.name: path for path in paths}
        selected = (
            arguments.get("tpr_path") or arguments.get("input_file") or arguments.get("input_path")
        )
        if not selected:
            raise ValueError("gromacs_tpr_path_required")
        path = project_source(arguments, selected)
        if path.suffix.lower() != ".tpr":
            raise ValueError("gromacs_prepared_tpr_required")
        return {path.name: path}

    def check(self, contents: Any, arguments: Any) -> Any:
        pipeline = _pipeline(arguments)
        if pipeline:
            coordinate, topology = pipeline["coordinate"], pipeline["topology"]
            if not all(contents.get(name) for name in (coordinate, topology)):
                raise ValueError("gromacs_pipeline_coordinates_or_topology_missing")
            from chem_compute_md.solution import check_gro_numbers

            workflow = _workflow(pipeline)
            check_gro_numbers(io.BytesIO(contents[coordinate]))
            blockers = resource_blockers(arguments)
            return {
                "blockers": [],
                "configuration_blockers": blockers,
                "can_submit": not blockers,
                "engine_adapter_version": self.adapter_version,
                "input_file": coordinate,
                "pipeline_sha256": _pipeline_digest(pipeline),
                "analysis_inputs": workflow["interface_inputs"],
                **(
                    {
                        "thermo_plans": [
                            dict(seed=row["seed"], **row["thermo_plan"])
                            for row in workflow["replicas"]
                        ]
                    }
                    if pipeline.get("collect_thermo")
                    else {}
                ),
                **(
                    {
                        "current_plans": [
                            dict(seed=row["seed"], **row["current_plan"])
                            for row in workflow["replicas"]
                        ]
                    }
                    if pipeline.get("collect_current")
                    else {}
                ),
            }
        names = list(contents)
        blockers = (
            []
            if len(names) == 1 and names[0].lower().endswith(".tpr")
            else ["gromacs_prepared_tpr_required"]
        )
        resources = resource_blockers(arguments)
        return {
            "blockers": blockers,
            "warnings": [
                "prepared TPR is an input identity; this adapter does not build a GROMACS system"
            ],
            "can_submit": not blockers and not resources,
            "configuration_blockers": resources,
            "input_file": names[0] if names else None,
            "engine_adapter_version": self.adapter_version,
            "requires_recompile_on_source_change": True,
        }

    def call(self, action: Any, arguments: Any) -> Any:
        if "lammps_protocol" in (arguments.get("parameters") or {}):
            from chem_compute_md.lammps_project import LammpsProjectEngine

            return LammpsProjectEngine(self.runtime).call(action, arguments)
        if action == "collect" and (pipeline := _pipeline(arguments)):
            result = super().call(action, arguments)
            prepared = arguments.get("_project_preparation_plan") or {}
            if (
                result.get("status") != "collected"
                or not result.get("integrity_passed")
                or result.get("blockers")
            ):
                return result
            if prepared.get("check", {}).get("pipeline_sha256") != _pipeline_digest(pipeline):
                return dict(result, md_handoff_unavailable="missing_or_changed_pipeline_plan")
            coordinate = (prepared.get("input_identity") or {}).get(pipeline["coordinate"], {})
            if not coordinate.get("sha256"):
                return dict(result, md_handoff_unavailable="missing_input_gro_identity")
            from .gromacs_interface import project_handoff

            pipeline = _collection_pipeline(arguments, pipeline)

            return dict(
                result, workdir=str(Path(arguments["workdir"]).resolve())
            ) | project_handoff(
                Path(arguments["workdir"]),
                pipeline,
                _workflow(pipeline),
                arguments.get("deffnm") or "md",
                coordinate["sha256"],
                result["output_identity"],
            )
        if action not in {"submit", "analyze"}:
            return super().call(action, arguments)
        args = {
            **arguments,
            "engine": self.engine_id,
            "operation": action,
            "project_operation": action,
            "tpr_path": Path(
                arguments.get("input_file") or arguments.get("tpr_path") or "md.tpr"
            ).name,
        }
        pipeline = _pipeline(arguments) if action == "submit" else None
        if action == "submit":
            blockers = resource_blockers(args)
            if blockers:
                return {"status": "blocked", "blockers": blockers, "can_submit": False}
            failure, record = self.runtime.check_prepared(args)
            if failure:
                return failure
            checked = (record.get("preparation_plan") or {}).get("check", {}).get("pipeline_sha256")
            if checked != (_pipeline_digest(pipeline) if pipeline else None):
                return {
                    "status": "blocked",
                    "blockers": ["gromacs_pipeline_changed_check_stale"],
                    "can_submit": False,
                }
            if pipeline:
                args.pop("tpr_path")
                args["pipeline"] = pipeline
            if arguments.get("execute") is True:
                staged = self.runtime.stage_prepared(args, prepared_record=record)
                if staged.get("blockers"):
                    return staged
            args["expected_input_identity"] = record["input_identity"]
        with project_runtime_scope(self.runtime):
            result = gromacs_runtime.md_engine_gromacs_run(args)
        if action == "submit" and result.get("job_id"):
            result["scheduler_identity"] = self.runtime.capture_scheduler_identity(
                args, result["job_id"]
            )
        return {**result, "submit_executed": result.get("submission_performed", False)}

    def script(self, arguments: Any) -> Any:
        raise ValueError("gromacs_uses_existing_engine_submit_handler")

    def output_names(self, arguments: Any) -> Any:
        if pipeline := _pipeline(arguments):
            from .gromacs_request_plan import _SAFE_BASENAME_RE, pipeline_artifacts

            workflow = _workflow(_collection_pipeline(arguments, pipeline))
            deffnm = arguments.get("deffnm") or "md"
            names = pipeline_artifacts(workflow, deffnm)
            if any(not _SAFE_BASENAME_RE.fullmatch(name) or ".." in name for name in names):
                raise ValueError("gromacs_artifact_name_invalid")
            # Small, optional pipeline receipts; do not transfer trajectories again.
            stamps = [
                f"r{seed}_{tail}.sha256"
                for seed in pipeline["seeds"]
                for tail in ("em", "nvt", "production", "production.trajectory")
            ]
            return list(dict.fromkeys([*names, *stamps]))
        deffnm = str(arguments.get("deffnm") or Path(arguments.get("input_file") or "run.tpr").stem)
        return [deffnm + suffix for suffix in (".log", ".edr", ".xtc", ".gro", ".cpt")] + [
            "stdout",
            "stderr",
        ]

    def log_names(self, arguments: Any) -> Any:
        return [self.output_names(arguments)[0], "stdout", "stderr"]

    def progress(self, logs: Any, arguments: Any) -> Any:
        return {
            "status": "observed",
            "percentage": None,
            "source_files": [item.get("name") for item in logs],
            "qualification": "md_progress_requires_explicit_step_observation",
        }
