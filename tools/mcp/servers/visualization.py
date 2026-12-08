from __future__ import annotations

import math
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


def tools() -> list[ToolSpec]:
    from chem_compute_core.scientific_plot import ScientificPlot, SpectrumProcessing

    document_schema = ScientificPlot.model_json_schema()
    definitions = document_schema.pop("$defs", {})
    plot_schema = object_schema({
        "operation": {"type": "string", "enum": ["validate", "from_result", "from_figure", "load", "save", "process", "preview", "export"]},
        "project_root": {"type": "string"}, "path": {"type": "string"},
        "task_id": {"type": "string"}, "figure_id": {"type": "string"},
        "document": document_schema, "base_sha256": {"type": "string"},
        "dataset_id": {"type": "string"}, "processing": SpectrumProcessing.model_json_schema(),
        "output_stem": {"type": "string"},
    }, required=["operation"])
    plot_schema["$defs"] = definitions
    return [
        ToolSpec(name="visualization_scientific_plot",
            description=("Create, edit, overlay, reopen and export a portable scientific figure document. "
                "from_result reuses an existing Gaussian/ORCA IR analysis; from_figure reuses a workbench figure. "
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
            description="Return or optionally launch the audited VESTA GUI wrapper.",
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


def visualization_scientific_plot(arguments: JsonDict) -> JsonDict:
    from chem_compute_core.scientific_plot import ScientificPlot, SpectrumProcessing
    from chem_compute_ops.project_application import ProjectApplication
    from chem_compute_ops.project_file_store import ProjectFileStore
    from chem_compute_ops.project_plots import ProjectPlotService, plot_from_figure
    from chem_compute_ops.workbench_projection_models import WorkbenchFigure
    from chem_compute_ops.workbench_projection_store import workbench_projection_path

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
        if operation == "from_result":
            record = application.task(arguments["task_id"]) or {}
            result = (record.get("operation_results") or {}).get("analyze") or {}
            document = plots.from_result({**result, "analysis_id": record.get("analysis_id"),
                "calculation_id": record.get("calculation_id")}, task_id=arguments["task_id"],
                engine=(record.get("context") or {}).get("engine", "unknown"))
        elif operation == "from_figure":
            projection_path = workbench_projection_path(application.project_root).relative_to(application.project_root).as_posix()
            projection = files.get(projection_path, format="json")["content"]
            raw = next((item for item in projection.get("figures", []) if item["figure_id"] == arguments["figure_id"]), None)
            if raw is None:
                raise ValueError("project_figure_not_found")
            document = plot_from_figure(WorkbenchFigure.model_validate(raw))
        elif operation in {"load", "process", "preview", "export"}:
            document, revision = plots.load(path)
            if operation == "load":
                return {"status": "ok", "path": path, "sha256": revision,
                        "document": document.model_dump(mode="json")}
            if operation == "process":
                document = plots.process(document, arguments["dataset_id"], SpectrumProcessing.model_validate(arguments["processing"]))
                return {"status": "saved", **plots.save(path, document, base_sha256=revision)}
            stem = arguments.get("output_stem") or str(Path(path).with_suffix("")) + "." + document.identity()[:12]
            return {"status": "exported", **plots.export(document, output_stem=stem, preview=operation == "preview")}
        elif operation == "save":
            document = ScientificPlot.model_validate(arguments["document"])
        else:
            raise ValueError("unknown_scientific_plot_operation")
        if path:
            return {"status": "saved", **plots.save(path, document, base_sha256=arguments.get("base_sha256"))}
        return {"status": "ok", "document": document.model_dump(mode="json"), "figure_identity": document.identity()}
    except (ValueError, OSError, KeyError, TypeError) as exc:
        return {"status": "blocked", "blockers": [str(exc)]}


def visualization_profile(_arguments: JsonDict) -> JsonDict:
    return {
        "status": "ok",
        "python": MAIN_PYTHON,
        "tools": {
            "vesta": local_command_path("vesta"),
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
    command = local_command_path("vesta")
    if not arguments.get("launch", False):
        return {
            "status": "ok",
            "command": command,
            "launch": False,
            "note": "VESTA is a GUI wrapper; launch only on request.",
        }
    return run_process(
        command=[command, *[str(arg) for arg in arguments.get("args") or []]],
        workdir=str(arguments.get("workdir") or tempfile.gettempdir()),
        timeout_seconds=int(arguments.get("timeout_seconds") or 10),
        tool_id="vesta",
        env_id="windows-gui",
        side_effect_level="P2_local_gui_launch",
        qualification_boundary="VESTA GUI launch result only",
    )
