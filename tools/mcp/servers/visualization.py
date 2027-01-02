from __future__ import annotations

import math
import shutil
import sys
import tempfile
from pathlib import Path

from chem_mcp_shared import (
    B_DRIVE_MAIN_PYTHON,
    JsonDict,
    ToolSpec,
    local_command_path,
    object_schema,
    run_process,
)

MAIN_PYTHON = str(B_DRIVE_MAIN_PYTHON)
_ANALYSIS_SERVICES = {}


def tools() -> list[ToolSpec]:
    from chem_compute_core.molecular_operations import OPERATIONS
    from chem_compute_core.scientific_plot import ScientificPlot, SpectrumProcessing

    document_schema = ScientificPlot.model_json_schema()
    definitions = document_schema.pop("$defs", {})
    plot_schema = object_schema({
        "operation": {"type": "string", "enum": ["validate", "from_result", "from_figure", "from_kinetic_sweep", "load", "save", "process", "preview", "export"]},
        "project_root": {"type": "string"}, "path": {"type": "string"},
        "task_id": {"type": "string"}, "figure_id": {"type": "string"},
        "task": {"type": "object", "description": "Read-only bridge_batch task with since_token and snapshot_page.inspect.kinetic_sweep or, for save, kinetic_channel.pathways. For coverage save instead use {source_plot, conditions or partial_pressures_bar, optional plot} to recompute from a project coverage ledger at a new path."},
        "format": {"type": "string", "enum": ["json", "csv"], "description": "from_kinetic_sweep or save with kinetic_channel or source_plot task: editable plot or CSV table at path. export: csv for saved Cantera temperature comparisons, CHE coverage points or signed reaction path levels and steps (output_stem.csv)."},
        "document": document_schema, "base_sha256": {"type": "string"},
        "dataset_id": {"type": "string"}, "processing": SpectrumProcessing.model_json_schema(),
        "output_stem": {"type": "string"},
        "formats": {"type": "array", "items": {"type": "string", "enum": ["png", "pdf", "svg"]}},
    }, required=["operation"])
    plot_schema["$defs"] = definitions
    return [
        ToolSpec(name="visualization_molecular_analysis",
            description=("Advanced Gaussian/ORCA analysis and portable molecular scenes. "
                "Import complete output, fchk or hess once; derive UV-Vis, Raman, spin-resolved orbitals, "
                "trajectory/internal coordinates, thermochemistry and NMR tables, vibration animations; "
                "sample CUBE profiles/slices/contours, integrate/combine full grids, generate mapped isosurfaces. "
                "Save/load/revise the same project documents; export PNG/PDF/SVG/GIF/XYZ/XLSX. "
                "Multiwfn operations use CHEM_COMPUTE_MULTIWFN_EXECUTABLE on the destination computer. "
                "Request distinct orbital_ids in source spin notation. Integration also returns "
                "integral_e for e/bohr^3 or e/angstrom^3 and squared_norm for bohr^-3/2. "
                "For conformer_inputs, audit an explicit Opt selection without writing: keep deck settings and "
                "output_stem, set parameters.review_only=true and workload_review={electronic_model, "
                "geometry_review:{rmsd_angstrom}, sources:[{candidate_id,engine,path,level}]} "
                "with optional spin_tolerance and single_point_model. For existing Freq/SP receipts include "
                "workload_review.child_review={max_rmsd_angstrom,sources:[...]}. Each source uses the optimized "
                "candidate's review_sources entry plus input_path from artifacts and the returned log path or task_id. "
                "Inspect child_inventory and unverified_representative_jobs. No scheduler lookup or thermal "
                "qualification. Missing logs do not authorize resubmission. "
                "Optionally supply workload_review.budget (original efficiency.budget with child demands and "
                "prior receipts; structure_sha256=optimized candidate_id, input_sha256=deck digest, method=method/basis, "
                "environment=gas or CPCM(water), constraints=none, source_ref=reviewed output path). "
                "Replace budget.receipts with workload.budget_handoff.receipts for a conditional child-only "
                "estimate, not new acceptance. "
                "For approved fixed gas geometry plus a CPCM SP only, use workload_review.single_point_approximation="
                "solvent_on_gas_geometry with gas electronic_model and named-solvent single_point_model. "
                "For separate input preparation use the same flag with followup_kind=single_point. "
                "Electronic comparison only, not solution thermochemistry. "
                "分子候选列表:区分重复帧与近镜像,缺档不等于未算;用总控的 ir_coverage_review 核对选峰起点。 "
                "PySCF: conformer_inputs with review_only=true returns representative pyscf_start data "
                "(not optimized geometries); optional single_point_review with selection and electronic_model "
                "(method=RHF, basis=sto-3g/3-21g/6-31g*/def2-svp, solvation_model=ddCOSMO, epsilon) returns "
                "local-runtime templates for two representatives; supply sources keyed by candidate_id "
                "(path, expected_sha256, exit_code) for fixed-geometry electronic energies only. "
                "reaction_free_energies with ensemble_only=true, gas RHF, native gradient, "
                "normal mode and RRHO logs. Each conformer needs path, expected_sha256, exit_code, "
                "degeneracy and pyscf_fragment (final atom, unit=Angstrom, charge, spin). "
                "For a new temperature at unchanged 1 atm, use temperature_k and recompute_rrho_at_temperature=true "
                "to verify the source totals and re-evaluate RRHO without a new optimization or Hessian. "
                "Use capabilities first for supported operations and explicit parameters."),
            input_schema=object_schema({
                "operation": {"type": "string", "enum": OPERATIONS},
                "project_root": {"type": "string"}, "path": {"type": "string"},
                "source_path": {"type": "string"}, "engine": {"type": "string", "enum": ["gaussian", "orca", "pyscf"]},
                "task_id": {"type": "string"},
                "segment_index": {"type": "integer", "minimum": 0},
                "output_path": {"type": "string"}, "output_stem": {"type": "string"},
                "plot_path": {"type": "string"}, "plot_base_sha256": {"type": "string"},
                "base_sha256": {"type": "string"}, "revision_id": {"type": "string"},
                "document": {"type": "object"}, "parameters": {"type": "object"},
                "field_path": {"type": "string"}, "grid": {"type": "object"},
                "scalar_unit": {"type": "string"}, "component": {"type": "string"},
                "max_points": {"type": "integer", "minimum": 1, "maximum": 2000000},
                "other_fields": {"type": "array", "items": {"type": "object"}}, "mapping": {"type": "object"},
                "formats": {"type": "array", "items": {"type": "string", "enum": ["png", "pdf", "svg"]}},
                "dpi": {"type": "integer", "minimum": 72, "maximum": 1200},
                "format": {"type": "string", "enum": ["json", "xlsx", "xyz", "cube", "obj", "ply"]},
                "family": {"type": "string", "enum": ["orbitals", "wavefunction", "surface", "grid", "interaction", "hirshfeld", "excitation", "reactivity","crosscheck"]},
                "native_operation": {"type": "string"}, "resources": {"type": "object"},
                "source_descriptor": {"type": "object"}, "companions": {"type": "object"},
                "analysis_parameters": {"type": "object"},
                "artifact_directory": {"type": "string"},
            }, required=["operation", "project_root"]), handler=visualization_molecular_analysis),
        ToolSpec(name="visualization_scientific_plot",
            description=("Create, edit, overlay, reopen and export a portable scientific figure document. "
                "from_result reuses an existing Gaussian/ORCA IR analysis. "
                "from_figure requires one available figure with data in this project's workbench. "
                "from_kinetic_sweep uses a recorded bridge_batch inspection task without rerunning solvers; pass path to save JSON or CSV. "
                "Preview and export require at least one visible curve or stick with data. "
                "save uses base_sha256 for existing files; process uses the existing IR kernel. "
                "preview exports a PNG; export writes 600 DPI PNG and vector PDF with physical styles and source references."),
            input_schema=plot_schema, handler=visualization_scientific_plot),
        ToolSpec(
            name="visualization_profile",
            description="Return audited visualization and rendering helpers.",
            input_schema=object_schema({}),
            handler=visualization_profile,
        ),
        ToolSpec(
            name="visualization_render_structure_png",
            description="Render a simple structure preview PNG using ASE and matplotlib.",
            input_schema=object_schema(
                {
                    "input_path": {"type": "string"},
                    "output_path": {"type": "string"},
                    "input_format": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 600},
                },
                required=["input_path", "output_path"],
            ),
            handler=visualization_render_structure_png,
        ),
        ToolSpec(
            name="visualization_render_xy_plot",
            description="Render a small XY plot PNG using matplotlib.",
            input_schema=object_schema(
                {
                    "x": {"type": "array", "items": {"type": "number"}},
                    "y": {"type": "array", "items": {"type": "number"}},
                    "output_path": {"type": "string"},
                    "title": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 600},
                },
                required=["x", "y", "output_path"],
            ),
            handler=visualization_render_xy_plot,
        ),
        ToolSpec(
            name="visualization_vesta_entrypoint",
            description="Check the local VESTA executable without opening it. Launch only on request.",
            input_schema=object_schema(
                {
                    "launch": {"type": "boolean"},
                    "args": {"type": "array", "items": {"type": "string"}},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 60},
                }
            ),
            handler=visualization_vesta_entrypoint,
        ),
    ]


def _ir_candidate_coverage(root, result, expected, symmetry):
    """Join only an exact selected-mode start, never infer a job or weight."""
    import math

    from mcp_research_tools import _ir_coverage_sources

    from servers.spectroscopy import _ir_mode

    try:
        if (not isinstance(expected, dict)
                or set(expected) != {"single", "optimized", "directions", "hessian", "source"}
                or expected["source"] != dict(path=result["source_path"], sha256=result["source_sha256"])):
            raise ValueError
        sources = {k: v["path"] for k, v in expected.items()}
        mode = _ir_mode(root, sources["single"], allow_area_only=True)
        pins, missing, record = _ir_coverage_sources(root, sources, mode)
        if missing or any(pin["sha256"] != expected[k]["sha256"] for k, pin in pins.items()):
            raise ValueError
        final, start = record["final"], record["initial"]
        if (record["converged"] is not True or final["unit"] != "Angstrom"
                or any(final[k] != start[k] for k in ("charge", "spin"))
                or [a[0] for a in final["atom"]] != [a[0] for a in start["atom"]]
                or not all(len(xyz) == 3 and all(math.isfinite(x) for x in xyz) for _, xyz in final["atom"])
                or mode["model"] != dict(method=record["method"], basis=record["basis"],
                                         charge=final["charge"], spin=final["spin"])
                or not math.isclose(record["frequencies_cm1"][mode["mode_1based"]-1], mode["raw"], abs_tol=1e-4)):
            raise ValueError
        rows = result["candidates"]
        matched, = [row for row in rows if row.get("pyscf_start") == start
                    and row.get("candidate_id") == record["candidate_id"]]
    except (ValueError, TypeError, OSError, IndexError, KeyError, OverflowError, RecursionError) as exc:
        raise ValueError("check_pinned_ir_sources_model_and_unique_ordered_candidate_start") from exc

    pending = []
    for row in rows:
        if "duplicate_of" in row:
            row["ir_evidence"] = "duplicate_start_not_an_independent_result"
        elif row is matched:
            row["ir_evidence"] = "selected_mode_linked_by_id_and_start"
        elif "pyscf_start" in row:
            row["ir_evidence"] = "no_matching_receipt_supplied"
            pending.append(row["frame_index"])
        else:
            row["ir_evidence"] = "not_reviewed"
    summary = dict(
        matched_frame_index=matched["frame_index"], candidate_id=matched["candidate_id"],
        mode=mode, optimized_sha256=pins["optimized"]["sha256"], unmatched_frame_indices=pending,
        completed_candidates=None, population_inferred=False, full_spectrum=False,
    )
    if symmetry and len(pending) == 2:
        # Preserve the original frame numbers; no rebuilding a two-frame file.
        summary["mirror_preview_scene"] = dict(frame_indices=pending, mirror_environment="unknown")
    return summary


def visualization_molecular_analysis(arguments: JsonDict) -> JsonDict:
    from chem_compute_campaign.project_analysis import build_analysis_readers
    from chem_compute_campaign.project_fields import build_project_field_registry
    from chem_compute_ops.project_analysis import ProjectAnalysisService
    from chem_compute_ops.project_application import ProjectApplication
    from chem_compute_ops.project_file_store import ProjectFileStore

    try:
        application = ProjectApplication(arguments["project_root"])
        files = ProjectFileStore(application.project_root, application.authority_context["evidence_root"],
            durable_store=application.durable_store, protection_snapshot=application.protection_snapshot)
        key = (str(application.project_root), str(application.authority_context["evidence_root"]))
        if arguments.get("engine") == "pyscf":
            from chem_compute_campaign.pyscf_ensemble import ensemble_reader

            if arguments["operation"] == "conformer_inputs":
                from chem_compute_campaign.pyscf_ensemble import solvent_pair

                service = ProjectAnalysisService(files)
                params = dict(arguments["parameters"])
                review = params.pop("single_point_review", None)
                coverage = params.pop("ir_coverage_review", None)
                if coverage is not None and (review is not None or "gas_frame_sources" in params):
                    raise ValueError("separate_ir_and_energy_reviews_required")
                read = service._source
                if "gas_frame_sources" in params:
                    from functools import partial

                    from chem_compute_campaign.pyscf_ensemble import gas_pair_preview
                    from mcp_research_tools import _read_solvent_receipt

                    read = partial(_read_solvent_receipt, files)
                    response = gas_pair_preview(arguments["source_path"], params, review, read)
                else:
                    response = service.conformer_inputs(dict(arguments, parameters=params), {})
                if coverage is not None and response["status"] == "ok" and response["result"]["status"] != "blocked":
                    result = response["result"]
                    result["ir_coverage_review"] = _ir_candidate_coverage(
                        arguments["project_root"], result, coverage, params.get("symmetry_aware"),
                    )
                if review is not None and response["status"] == "ok" and response["result"]["status"] != "blocked":
                    result = response["result"]
                    result["single_point_review"] = solvent_pair(result, review, read)
                return response
            if arguments["operation"] != "reaction_free_energies":
                raise ValueError("pyscf_gas_rhf_rrho_ensemble_only")
            # The input bindings belong only to this call, never to a cached service.
            reader = ensemble_reader(arguments["parameters"])
            return ProjectAnalysisService(files, readers={"pyscf": reader}).execute(arguments)
        service = _ANALYSIS_SERVICES.get(key)
        if service is None:
            service = ProjectAnalysisService(files, readers=build_analysis_readers(),
                field_registry=build_project_field_registry(), read_task=application.task)
            _ANALYSIS_SERVICES[key] = service
        if arguments.get("operation")=="conformer_inputs":
            from chem_compute_gaussian.input_validation import conformer_input as gaussian
            from chem_compute_gaussian.input_validation import (
                conformer_template as gaussian_template,
            )
            from chem_compute_orca.inputs import conformer_input, conformer_template

            response = service.conformer_inputs(arguments, {
                "orca": conformer_input, "gaussian": gaussian,
                "orca_template": conformer_template, "gaussian_template": gaussian_template,
            })
            params = arguments["parameters"]
            workload = response.get("result", {}).get("workload")
            if workload is not None and "budget" in params["workload_review"]:
                from chem_compute_campaign.budget import molecular_budget_handoff

                workload["budget_handoff"] = molecular_budget_handoff(
                    params, arguments["engine"], workload["child_inventory"],
                )
            return response
        return service.execute(arguments)
    except (ValueError, OSError, KeyError, TypeError, IndexError) as exc:
        return {"status": "blocked", "blockers": [str(exc)], "error_code": getattr(exc, "code", type(exc).__name__)}


def visualization_scientific_plot(arguments: JsonDict) -> JsonDict:
    from chem_compute_core.scientific_plot import ScientificPlot, SpectrumProcessing
    from chem_compute_ops.project_application import ProjectApplication
    from chem_compute_ops.project_file_store import ProjectFileStore
    from chem_compute_ops.project_plots import ProjectPlotService, plot_from_figure
    from chem_compute_ops.workbench_projection_models import WorkbenchFigure
    from chem_compute_ops.workbench_projection_store import (
        validate_projection_workspace,
        workbench_projection_path,
    )

    try:
        operation = arguments["operation"]
        if operation == "validate":
            document = ScientificPlot.model_validate(arguments["document"])
            return {"status": "valid", "figure_identity": document.identity()}
        application = ProjectApplication(arguments["project_root"])
        files = ProjectFileStore(application.project_root, application.authority_context["evidence_root"],
            durable_store=application.durable_store, protection_snapshot=application.protection_snapshot)
        plots = ProjectPlotService(files)
        path = arguments.get("path")
        evidence: JsonDict = {}
        if operation == "from_kinetic_sweep":
            from chem_compute_campaign.kinetic_sweep_artifact import sweep_artifact, sweep_csv

            task = arguments.get("task")
            if not isinstance(task, dict) or "document" in arguments:
                raise ValueError("expected_recorded_kinetic_sweep_inspection")
            table = arguments.get("format") == "csv"
            if table != bool(path and Path(path).suffix.lower() == ".csv"):
                raise ValueError("kinetic_sweep_csv_requires_csv_format_and_path")
            report, receipt = sweep_artifact(task, application.project_root, table=table)
            evidence["kinetic_sweep"] = receipt
            if table:
                result = files.save(path, {"type": "file", "format": "text",
                    "content": sweep_csv(report, receipt["snapshot_token"]), "base_sha256": arguments.get("base_sha256")})
                return {"status": "saved", "path": path, "sha256": result["hash"], **evidence}
            document = ScientificPlot.model_validate(report["plot"]["document"])
        elif operation == "from_result":
            record = application.task(arguments["task_id"]) or {}
            result = (record.get("operation_results") or {}).get("analyze") or {}
            document = plots.from_result({**result, "analysis_id": record.get("analysis_id"),
                "calculation_id": record.get("calculation_id")}, task_id=arguments["task_id"],
                engine=(record.get("context") or {}).get("engine", "unknown"))
        elif operation == "from_figure":
            projection_path = workbench_projection_path(application.project_root)
            relative = projection_path.relative_to(application.project_root).as_posix()
            projection = files.get(relative, format="json")["content"]
            if not isinstance(projection, dict) or not isinstance(projection.get("figures"), list):
                raise ValueError("invalid_project_projection")
            validate_projection_workspace(projection_path, projection.get("workspace_id", ""), require_bound=True)
            matches = [item for item in projection["figures"] if isinstance(item, dict)
                       and item.get("figure_id") == arguments["figure_id"]]
            if not matches:
                raise ValueError("project_figure_not_found")
            if len(matches) != 1:
                raise ValueError("project_figure_ambiguous")
            document = plot_from_figure(WorkbenchFigure.model_validate(matches[0]))
        elif operation in {"load", "process", "preview", "export"}:
            document, revision = plots.load(path)
            if operation == "load":
                return {"status": "ok", "path": path, "sha256": revision,
                        "document": document.model_dump(mode="json")}
            if operation == "process":
                document = plots.process(document, arguments["dataset_id"], SpectrumProcessing.model_validate(arguments["processing"]))
                return {"status": "saved", **plots.save(path, document, base_sha256=revision)}
            stem = arguments.get("output_stem") or str(Path(path).with_suffix("")) + "." + document.identity()[:12]
            if operation == "export" and arguments.get("format") == "csv":
                from chem_compute_campaign.free_energy_coverage_plot import coverage_csv

                if arguments.get("formats"):
                    raise ValueError("choose_coverage_csv_or_image_formats")
                output = stem + ".csv"
                if document.figure_id == "che-reaction-path":
                    from chem_compute_campaign.free_energy_plot import path_levels_csv

                    content = path_levels_csv(document)
                elif document.figure_id.startswith(("cantera-", "pair-window-")):
                    from chem_compute_campaign.cantera_rate_plot import rate_csv

                    content = rate_csv(document)
                else:
                    content = coverage_csv(document)
                result = files.save(output, {"type": "file", "format": "text",
                    "content": content, "base_sha256": arguments.get("base_sha256")})
                return {"status": "exported", "path": output, "sha256": result["hash"],
                        "figure_identity": document.identity(), "source_revision": revision}
            return {"status": "exported", **plots.export(document, output_stem=stem, preview=operation == "preview", formats=arguments.get("formats"))}
        elif operation == "save" and isinstance(arguments.get("task"), dict) and "source_plot" in arguments["task"]:
            from chem_compute_campaign.free_energy_coverage_plot import (
                coverage_csv,
                recondition_coverage,
            )

            task = arguments["task"]
            source = task["source_plot"]
            table = arguments.get("format") == "csv"
            if ("document" in arguments or not isinstance(source, str) or not path
                    or Path(source) == Path(path) or table != (Path(path).suffix.lower() == ".csv")):
                raise ValueError("expected_coverage_source_and_distinct_output_path")
            prior, revision = plots.load(source)
            document = recondition_coverage(prior, revision, task)
            evidence.update(source_revision=revision, source_figure_identity=prior.identity(),
                            derived_from="stored_coverage_ledger")
            if table:
                result = files.save(path, {"type": "file", "format": "text",
                    "content": coverage_csv(document), "base_sha256": arguments.get("base_sha256")})
                return {"status": "saved", "path": path, "sha256": result["hash"],
                        "figure_identity": document.identity(), **evidence}
        elif operation == "save" and "task" in arguments:
            from chem_compute_campaign.kinetic_pathways import path_artifact, path_csv

            table = arguments.get("format") == "csv"
            if ("document" in arguments or not isinstance(arguments["task"], dict) or not path
                    or table != (Path(path).suffix.lower() == ".csv")):
                raise ValueError("expected_saved_channel_task_and_matching_output_path")
            document, payload = path_artifact(arguments["task"], application.project_root)
            evidence["kinetic_channel"] = payload["context"]
            if table:
                identity = document.identity()
                result = files.save(path, {"type": "file", "format": "text",
                    "content": path_csv(payload, identity), "base_sha256": arguments.get("base_sha256")})
                return {"status": "saved", "path": path, "sha256": result["hash"],
                        "figure_identity": identity, **evidence}
        elif operation == "save":
            document = ScientificPlot.model_validate(arguments["document"])
        else:
            raise ValueError("unknown_scientific_plot_operation")
        if path:
            return {"status": "saved", **evidence, **plots.save(path, document, base_sha256=arguments.get("base_sha256"))}
        return {"status": "ok", **evidence, "document": document.model_dump(mode="json"), "figure_identity": document.identity()}
    except (ValueError, OSError, KeyError, TypeError) as exc:
        return {"status": "blocked", "blockers": [str(exc)]}


def _vesta_command() -> str:
    command = local_command_path("vesta")
    if command == "vesta" and sys.platform == "darwin":
        for directory in (Path("/Applications"), Path.home() / "Applications"):
            executable = shutil.which(str(directory / "VESTA.app/Contents/MacOS/VESTA"))
            if executable:
                return executable
    return command


def visualization_profile(_arguments: JsonDict) -> JsonDict:
    return {
        "status": "ok",
        "python": MAIN_PYTHON,
        "tools": {
            "vesta": _vesta_command(),
            "matplotlib": "main-python",
            "ase": "main-python",
        },
    }


def visualization_render_structure_png(arguments: JsonDict) -> JsonDict:
    code = """
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ase.io import read
from ase.visualize.plot import plot_atoms
input_path, output_path, input_format = sys.argv[1:4]
atoms = read(input_path, format=input_format or None)
fig, ax = plt.subplots(figsize=(4, 4))
plot_atoms(atoms, ax, radii=0.35, rotation=("45x,30y,0z"))
ax.set_axis_off()
fig.tight_layout()
with open(output_path, "xb") as output:
    fig.savefig(output, format=Path(output_path).suffix.lstrip(".") or "png", dpi=150)
print(f"rendered atoms={len(atoms)}")
"""
    return run_process(
        command=[
            MAIN_PYTHON,
            "-c",
            code,
            str(arguments["input_path"]),
            str(arguments["output_path"]),
            str(arguments.get("input_format") or ""),
        ],
        timeout_seconds=int(arguments.get("timeout_seconds") or 120),
        expected_outputs=[str(arguments["output_path"])],
        workdir=str(Path(str(arguments["output_path"])).resolve().parent),
        tool_id="ase-matplotlib-render",
        env_id="main-python",
        side_effect_level="P2_local_file_write",
        qualification_boundary="visual render file result only",
    )


def visualization_render_xy_plot(arguments: JsonDict) -> JsonDict:
    x, y = arguments["x"], arguments["y"]
    if (
        not isinstance(x, list)
        or not isinstance(y, list)
        or not x
        or len(x) != len(y)
        or len(x) > 100_000
        or any(
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
            for value in x + y
        )
    ):
        return {
            "status": "BLOCK",
            "blockers": ["finite_equal_nonempty_xy_arrays_required_max_100000"],
        }
    code = """
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
x = json.loads(sys.argv[1])
y = json.loads(sys.argv[2])
output_path = sys.argv[3]
title = sys.argv[4]
fig, ax = plt.subplots(figsize=(4, 3))
ax.plot(x, y, marker="o")
ax.set_title(title or "plot")
ax.set_xlabel("x")
ax.set_ylabel("y")
fig.tight_layout()
with open(output_path, "xb") as output:
    fig.savefig(output, format=Path(output_path).suffix.lstrip(".") or "png", dpi=150)
print(f"rendered points={len(x)}")
"""
    return run_process(
        command=[
            MAIN_PYTHON,
            "-c",
            code,
            __import__("json").dumps(arguments["x"]),
            __import__("json").dumps(arguments["y"]),
            str(arguments["output_path"]),
            str(arguments.get("title") or ""),
        ],
        timeout_seconds=int(arguments.get("timeout_seconds") or 120),
        expected_outputs=[str(arguments["output_path"])],
        workdir=str(Path(str(arguments["output_path"])).resolve().parent),
        tool_id="matplotlib-xy-render",
        env_id="main-python",
        side_effect_level="P2_local_file_write",
        qualification_boundary="visual plot file result only",
    )


def visualization_vesta_entrypoint(arguments: JsonDict) -> JsonDict:
    command = _vesta_command()
    if not arguments.get("launch", False):
        return {
            "status": "ok",
            "command": command,
            "available": shutil.which(command) is not None,
            "launch": False,
            "note": "VESTA is a GUI wrapper; launch only on request.",
        }
    return run_process(
        command=[command, *[str(arg) for arg in arguments.get("args") or []]],
        workdir=str(arguments.get("workdir") or tempfile.gettempdir()),
        timeout_seconds=int(arguments.get("timeout_seconds") or 10),
        tool_id="vesta",
        env_id={"win32": "windows-gui", "darwin": "macos-gui"}.get(sys.platform, "local-gui"),
        side_effect_level="P2_local_gui_launch",
        qualification_boundary="VESTA GUI launch result only",
    )
