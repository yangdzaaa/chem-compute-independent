"""Local runtimes, legacy search and diagnostic tool declarations."""
from __future__ import annotations

from typing import Any

from chem_mcp_shared import ToolSpec
from mcp_schemas import object_schema as object_schema


def design_kb_tools(_handlers: dict[str, Any]) -> list[ToolSpec]:
    return [
        ToolSpec(
            name="design_kb_refresh_doc_index",
            description="Regenerate DOC_INDEX.yaml from the current desktop design document tree.",
            input_schema=object_schema(
                {
                    "docs_root": {"type": "string", "pattern": r"\S"},
                }
            ),
            handler=_handlers['design_kb_refresh_doc_index'],
        ),
        ToolSpec(
            name="design_kb_refresh",
            description=(
                "Regenerate DOC_INDEX.yaml and optionally rebuild the SQLite vector index. "
                "The default db is .kb/design_kb.sqlite under docs_root. A max_chunks cap "
                "that omits records produces a partial index."
            ),
            input_schema=object_schema(
                {
                    "docs_root": {"type": "string", "pattern": r"\S"},
                    "db": {"type": "string", "pattern": r"\S"},
                    "provider": {"type": "string", "pattern": r"\S"},
                    "model": {"type": "string", "pattern": r"\S"},
                    "include_large_raw": {"type": "boolean"},
                    "max_chunks": {"type": "integer", "minimum": 1},
                    "rebuild_vector_index": {"type": "boolean"},
                    "full_rebuild": {"type": "boolean"},
                }
            ),
            handler=_handlers['design_kb_refresh'],
        ),
        ToolSpec(
            name="design_kb_verify",
            description=(
                "Read-only check of design index metadata, source content and embedding shape. "
                "The default db is .kb/design_kb.sqlite under docs_root."
            ),
            input_schema=object_schema(
                {
                    "docs_root": {"type": "string", "pattern": r"\S"},
                    "db": {"type": "string", "pattern": r"\S"},
                    "provider": {"type": "string", "pattern": r"\S"},
                    "model": {"type": "string", "pattern": r"\S"},
                }
            ),
            handler=_handlers['design_kb_verify'],
        ),
        ToolSpec(
            name="design_kb_query",
            description="Query original design document pointers. Semantic mode requires the indexed provider and model. Lexical search uses no embedding service.",
            input_schema=object_schema(
                {
                    "query": {"type": "string", "minLength": 1, "pattern": r"\S"},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 30},
                    "db": {"type": "string", "pattern": r"\S"},
                    "provider": {"type": "string", "pattern": r"\S"},
                    "model": {"type": "string", "pattern": r"\S"},
                    "owner": {"type": "string"},
                    "slice_id": {"type": "string"},
                    "capability_id": {"type": "string"},
                    "query_mode": {"type": "string", "enum": ["lexical", "semantic"]},
                },
                required=["query"],
            ),
            handler=_handlers['design_kb_query'],
        ),
        ToolSpec(
            name="design_kb_slice_gate",
            description="Run the pre-development retrieval gate for one implementation slice.",
            input_schema=object_schema(
                {
                    "slice_id": {"type": "string", "pattern": r"\S"},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 20},
                    "db": {"type": "string", "pattern": r"\S"},
                    "provider": {"type": "string", "pattern": r"\S"},
                    "model": {"type": "string", "pattern": r"\S"},
                    "query_mode": {"type": "string", "enum": ["lexical", "semantic"]},
                },
                required=["slice_id"],
            ),
            handler=_handlers['design_kb_slice_gate'],
        ),
        ToolSpec(
            name="design_kb_read_doc",
            description="Read a bounded slice of an original design document by returned path.",
            input_schema=object_schema(
                {
                    "path": {"type": "string", "pattern": r"\S"},
                    "docs_root": {"type": "string", "pattern": r"\S"},
                    "start_line": {"type": "integer", "minimum": 1},
                    "max_lines": {"type": "integer", "minimum": 1, "maximum": 500},
                    "max_chars": {"type": "integer", "minimum": 100, "maximum": 50000},
                },
                required=["path"],
            ),
            handler=_handlers['design_kb_read_doc'],
        ),
    ]


def legacy_reuse_tools(_handlers: dict[str, Any]) -> list[ToolSpec]:
    return [
        ToolSpec(
            name="legacy_search",
            description=(
                "Search old project files for literal matches. Check missing_roots before interpreting "
                "an empty result. truncated=true means more matching lines exist."
            ),
            input_schema=object_schema(
                {
                    "query": {"type": "string", "pattern": r"\S"},
                    "roots": {"type": "array", "items": {"type": "string", "pattern": r"\S"}},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 100},
                    "max_file_bytes": {"type": "integer", "minimum": 1000, "maximum": 5000000},
                },
                required=["query"],
            ),
            handler=_handlers['legacy_search'],
        ),
        ToolSpec(
            name="legacy_read_file",
            description="Read a bounded window from an old project file.",
            input_schema=object_schema(
                {
                    "path": {"type": "string", "pattern": r"\S"},
                    "start_line": {"type": "integer", "minimum": 1},
                    "max_lines": {"type": "integer", "minimum": 1, "maximum": 500},
                    "max_chars": {"type": "integer", "minimum": 100, "maximum": 50000},
                },
                required=["path"],
            ),
            handler=_handlers['legacy_read_file'],
        ),
        ToolSpec(
            name="legacy_anchor_lookup",
            description="Match anchor_id exactly or search the text of legacy anchor records with query.",
            input_schema=object_schema(
                {
                    "anchor_id": {"type": "string"},
                    "query": {"type": "string"},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 50},
                },
            ),
            handler=_handlers['legacy_anchor_lookup'],
        ),
        ToolSpec(
            name="legacy_list_roots",
            description="List configured old project roots and authority docs.",
            input_schema=object_schema({}),
            handler=lambda _arguments: _handlers['legacy_list_roots'](),
        ),
    ]


def local_runtime_tools(_handlers: dict[str, Any]) -> list[ToolSpec]:
    return [
        ToolSpec(
            name="local_list_tools",
            description="List tools resolved on the current computer that can be called directly.",
            input_schema=object_schema({"filter": {"type": "string"}}),
            handler=_handlers['local_list_tools'],
        ),
        ToolSpec(
            name="local_get_tool",
            description="Return one local tool's resolved command path and call boundary.",
            input_schema=object_schema({"tool_id": {"type": "string"}}, required=["tool_id"]),
            handler=_handlers['local_get_tool'],
        ),
        ToolSpec(
            name="local_run_tool",
            description="Directly run a registered local tool or wrapper with structured stdout/stderr/artifact output.",
            input_schema=object_schema(
                {
                    "tool_id": {"type": "string"},
                    "args": {"type": "array", "items": {"type": "string"}},
                    "workdir": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 3600},
                    "expected_outputs": {"type": "array", "items": {"type": "string", "pattern": r"\S"}},
                },
                required=["tool_id", "workdir"],
            ),
            handler=_handlers['local_run_tool'],
        ),
        ToolSpec(
            name="local_list_python_envs",
            description="List configured local Python environments.",
            input_schema=object_schema({}),
            handler=lambda _arguments: {"status": "ok", "python_envs": _handlers['python_env_registry']()},
        ),
        ToolSpec(
            name="local_run_python_env",
            description=(
                "Run code, script or module in registered Python. Optional PySCF if installed: molecular "
                "single point, optimization and frequency (分子单点能、分子优化与频率). "
                "Choose exactly one entry point and an existing absolute workdir. Verify model support; "
                "pass geometry as data, not code. No automatic installation or engine selection."
            ),
            input_schema=object_schema(
                {
                    "env_id": {"type": "string", "pattern": r"\S"},
                    "code": {"type": "string"},
                    "script": {"type": "string"},
                    "module": {"type": "string"},
                    "args": {"type": "array", "items": {"type": "string"}},
                    "workdir": {"type": "string", "pattern": r"\S"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 3600},
                    "expected_outputs": {"type": "array", "items": {"type": "string", "pattern": r"\S"}},
                },
                required=["env_id", "workdir"],
            ) | {
                # The handler strips each value and ignores blank alternatives.
                "oneOf": [
                    {"required": [key], "properties": {key: {"pattern": r"\S"}}}
                    for key in ("code", "script", "module")
                ],
            },
            handler=_handlers['local_run_python_env'],
            examples=({
                "env_id": "main-python", "workdir": "/project",
                "code": "import sys; print(sys.version)", "timeout_seconds": 10,
            },),
        ),
    ]


def wsl_runtime_tools(_handlers: dict[str, Any]) -> list[ToolSpec]:
    return [
        ToolSpec(
            name="wsl_list_commands",
            description="Check WSL launcher availability and list command names. Linux tools remain unprobed.",
            input_schema=object_schema({"filter": {"type": "string"}}),
            handler=_handlers['wsl_list_commands'],
        ),
        ToolSpec(
            name="wsl_run_command",
            description=(
                "Run a WSL executable with an argument array. Relative expected_outputs refer "
                "to the Linux workdir. Missing or unverified outputs give partial results."
            ),
            input_schema=object_schema(
                {
                    "executable": {"type": "string", "pattern": r"\S"},
                    "args": {"type": "array", "items": {"type": "string"}},
                    "workdir": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 3600},
                    "expected_outputs": {"type": "array", "items": {"type": "string", "pattern": r"\S"}},
                },
                required=["executable"],
            ),
            handler=_handlers['wsl_run_command'],
        ),
        ToolSpec(
            name="wsl_run_shell",
            description="Run a WSL bash command for module/source/pipeline/redirection workflows.",
            input_schema=object_schema(
                {
                    "command": {"type": "string", "pattern": r"\S"},
                    "workdir": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 3600},
                    "expected_outputs": {"type": "array", "items": {"type": "string", "pattern": r"\S"}},
                },
                required=["command"],
            ),
            handler=_handlers['wsl_run_shell'],
        ),
        ToolSpec(
            name="wsl_run_python",
            description="Run exactly one of code, script or module through a WSL Python executable.",
            input_schema=object_schema(
                {
                    "python": {"type": "string"},
                    "code": {"type": "string"},
                    "script": {"type": "string"},
                    "module": {"type": "string"},
                    "args": {"type": "array", "items": {"type": "string"}},
                    "workdir": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 3600},
                    "expected_outputs": {"type": "array", "items": {"type": "string", "pattern": r"\S"}},
                },
            ) | {
                "oneOf": [
                    {"required": [key], "properties": {key: {"pattern": r"\S"}}}
                    for key in ("code", "script", "module")
                ],
            },
            handler=_handlers['wsl_run_python'],
        ),
        ToolSpec(
            name="wsl_run_registered_tool",
            description="Run an audited WSL command or WSL-backed wrapper by tool ID.",
            input_schema=object_schema(
                {
                    "tool_id": {"type": "string"},
                    "args": {"type": "array", "items": {"type": "string"}},
                    "workdir": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 3600},
                    "expected_outputs": {"type": "array", "items": {"type": "string", "pattern": r"\S"}},
                },
                required=["tool_id"],
            ),
            handler=_handlers['wsl_run_registered_tool'],
        ),
    ]


def vaspkit_vtst_tools(_handlers: dict[str, Any]) -> list[ToolSpec]:
    return [
        ToolSpec(
            name="vaspkit_vtst_profile",
            description="Discover the installed local VASPKIT version, configured PBE library and actual menu catalog. The catalog separates output-verified local tasks, terminal-only tasks, tasks with observed invalid output and tasks routed to remote processing. Historical hints are target-specific. Set probe_remote for a live check.",
            input_schema=object_schema(
                {
                    "probe_local": {"type": "boolean"},
                    "include_local_menu_catalog": {
                        "type": "boolean",
                        "description": "Walk the actual installed top-level menus and return every discovered task with its current local/remote route status.",
                    },
                    "probe_remote": {"type": "boolean"},
                    "target": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300},
                }
            ),
            handler=_handlers['vaspkit_vtst_profile'],
        ),
        ToolSpec(
            name="vaspkit_run_task",
            description="Run VASPKIT menu tasks. Local-wrapper supports bounded preparations and output-verified DOS, band and band-gap analyses listed by vaspkit_vtst_profile, plus task 402 through a local PTY with POSCAR readback verification. For local 402, workdir must be the absolute directory containing POSCAR. Use remote TTY for remote 402 and remote VASPKIT beside large files such as CHGCAR/WAVECAR.",
            input_schema=object_schema(
                {
                    "backend": {"type": "string"},
                    "task_lines": {"type": "array", "items": {"type": "string"}},
                    "remote_root": {"type": "string"},
                    "verify_analysis": {
                        "type": "boolean",
                        "description": "For remote 111, 116, 211, 252, or 911, parse fresh results in the job directory and return derived summaries.",
                    },
                    "analysis_dir": {"type": "string", "description": "Stable directory directly below the project's analyses directory."},
                    "expected_kpoints": {"type": "object", "description": "Validate generated KPOINTS against mesh, centering (Gamma or Monkhorst-Pack) and shift. Nonmatching output is failed even with exit_code=0."},
                    "workdir": {
                        "type": "string",
                        "description": "For local task 402, the absolute directory containing the input POSCAR. VASPKIT runs in this directory and POSCAR_FIX.vasp is read back for verification.",
                    },
                    "target": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 7200},
                    "expected_outputs": {"type": "array", "items": {"type": "string"}},
                    "tty": {
                        "type": "boolean",
                        "description": "Use a remote terminal for VASPKIT prompts that read from the terminal device. Terminal output combines stdout and stderr.",
                        "default": False,
                    },
                },
                required=["backend", "task_lines"],
            ),
            handler=_handlers['vaspkit_run_task'],
        ),
        ToolSpec(
            name="vaspkit_run_command",
            description="Run VASPKIT CLI with optional stdin. local-wrapper supports the lightweight tasks in vaspkit_vtst_profile and reads only their named local inputs. Local task 402 requires workdir to be the absolute directory containing POSCAR. Use remote for large calculation files and report the derived outputs.",
            input_schema=object_schema(
                {
                    "backend": {"type": "string"},
                    "executable": {"type": "string"},
                    "args": {"type": "array", "items": {"type": "string"}},
                    "stdin_lines": {"type": "array", "items": {"type": "string"}},
                    "expected_kpoints": {"type": "object", "description": "Validate generated KPOINTS against mesh, centering and shift, independently of process exit code."},
                    "workdir": {
                        "type": "string",
                        "description": "For local task 402, the absolute directory containing the input POSCAR. VASPKIT runs in this directory and POSCAR_FIX.vasp is read back for verification.",
                    },
                    "target": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 7200},
                    "expected_outputs": {"type": "array", "items": {"type": "string"}},
                    "tty": {
                        "type": "boolean",
                        "description": "Use a remote terminal for interactive prompts. Terminal output combines stdout and stderr.",
                        "default": False,
                    },
                },
                required=["backend"],
            ),
            handler=_handlers['vaspkit_run_command'],
        ),
        ToolSpec(
            name="vtst_run_script",
            description="Run a supported VTST script via local-wrapper, WSL or remote. Missing local scripts return vtst_script_unavailable.",
            input_schema=object_schema(
                {
                    "backend": {"type": "string"},
                    "script_name": {"type": "string"},
                    "args": {"type": "array", "items": {"type": "string"}},
                    "workdir": {"type": "string"},
                    "target": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 7200},
                    "expected_outputs": {"type": "array", "items": {"type": "string"}},
                },
                required=["backend", "script_name"],
            ),
            handler=_handlers['vtst_run_script'],
        ),
        ToolSpec(
            name="vaspkit_generate_kpoints",
            description="Render KPOINTS with built-in templates. gamma preserves the mesh (default 1x1x1); gamma-only requires 1x1x1 and zero shift. For a mesh computed by the installed VASPKIT, use vaspkit_run_task with task 102 or project prepare with vaspkit_kspacing.",
            input_schema=object_schema(
                {
                    "workdir": {"type": "string"},
                    "mode": {"type": "string"},
                    "mesh": {"type": "array", "items": {"type": "integer"}},
                    "shift": {"type": "array", "items": {"type": "number"}},
                    "line_path": {"type": "array", "items": {"type": "string"}},
                    "write": {"type": "boolean"},
                },
                required=["workdir", "mode"],
            ),
            handler=_handlers['vaspkit_generate_kpoints'],
        ),
        ToolSpec(
            name="vaspkit_dos_postprocess",
            description="Parse or plan VASPKIT DOS post-processing from DOSCAR.",
            input_schema=object_schema({"workdir": {"type": "string"}}, required=["workdir"]),
            handler=_handlers['vaspkit_dos_postprocess'],
        ),
        ToolSpec(
            name="vaspkit_band_postprocess",
            description="Parse or plan VASPKIT band post-processing from EIGENVAL/PROCAR.",
            input_schema=object_schema({"workdir": {"type": "string"}}, required=["workdir"]),
            handler=_handlers['vaspkit_band_postprocess'],
        ),
        ToolSpec(
            name="vaspkit_neb_postprocess",
            description="Parse NEB energies and summarize VASPKIT/VTST post-processing readiness.",
            input_schema=object_schema({"workdir": {"type": "string"}}, required=["workdir"]),
            handler=_handlers['vaspkit_neb_postprocess'],
        ),
        ToolSpec(
            name="vtst_neb_check",
            description="Check VTST NEB directory/output readiness.",
            input_schema=object_schema({"workdir": {"type": "string"}}, required=["workdir"]),
            handler=_handlers['vtst_neb_check'],
        ),
        ToolSpec(
            name="vtst_neb_summarize",
            description="Review sampled NEB profiles and optionally export a new neb-report directory. "
                        "Check current_output_review for endpoint, ionic step, force and energy conflicts; "
                        "partial can retain a sampled profile, not a verified saddle.",
            input_schema=object_schema({"workdir": {"type": "string"}, "write": {"type": "boolean"}},
                                       required=["workdir"]),
            annotations={"readOnlyHint": False, "destructiveHint": False},
            handler=_handlers['vtst_neb_summarize'],
        ),
    ]
