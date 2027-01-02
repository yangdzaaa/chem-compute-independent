"""MCP adapter for the shared ordinary engine application implementation."""

import sys

from chem_compute_core.project_runtime_ports import configure_project_runtime
from chem_compute_core.runtime_support import ToolSpec
from chem_compute_ops.project_execution import ProjectExecutionRuntime

from chem_compute_md import gromacs_runtime as _implementation

configure_project_runtime(ProjectExecutionRuntime())
_base_tools = getattr(_implementation, "_base_md_engine_tools", _implementation.tools)


def tools() -> list[ToolSpec]:
    from chem_compute_md.aimd_local_run import REQUEST

    from servers.vasp_single_point import with_vasp_geometry

    return [
        *_base_tools(),
        ToolSpec(
            name="md_engine_aimd_run",
            description=(
                "Prepare, start once, observe or resume bounded local CP2K Quickstep or Quantum ESPRESSO "
                "PWscf single-point, NVE/NVT MD or fixed-cell optimization. Execute with a prepared "
                "input hash and immutable attempt ID. Supports controlled PWscf MD stop. QE single-point status reports qe_force_review. "
                "With sealed Selective Dynamics use its validation_dft as chem_compute_campaign_evidence_matrix "
                "validation.frames[].dft for raw same-frame forces (mask_basis=direct, 3D PBC). Compare energies "
                "with compare_qe_to={run_id,attempt,receipt_sha256,kind}. Use kind=configuration for "
                "two poses on the same grid or mesh (default) for a sampling check. "
                "QE 单点复用收敛记录: 加密网格时查两构型的位点能差漂移 (meV/胞) 及追加配对下界, "
                "不代表截断能收敛。固定网格的两态能量差对截断的敏感性: status.qe_gap_scan 用 axis=cutoff 和两对回执。"
                "For paired QE k-point refinement, status.qe_gap_scan takes pinned "
                "pairs of current/reference and tolerance_mev_per_cell for a local last-three spread check. "
                "For md_analysis_aimd use trajectory_ingest.project_root and ordered "
                "trajectory_ingest.segment entries to join verified attempts. Finished "
                "segments include the final native step for sealed replay. "
                "VASP POSCAR/CONTCAR 单点复算: prepare with protocol.task=single_point, "
                "geometry.vasp_path, periodic_boundary_flags=[true,true,true] and only method.engine "
                "for a geometry preview. Pin geometry.sha256 before full prepare/run. "
                "Or replace vasp_path with poscar_content, expected_structure_sha256 and recovery_frame "
                "from one VASP geometry_candidate.preview.arguments snapshot. For QE surfaces, set false on "
                "vacuum axes and supply method.kpoints (1 on those axes), optionally kpoints_strategy. "
                "Alternatively pass vasp_validate_input_set.input_settings.kpoints unchanged as "
                "method.vasp_kpoints for a regular mesh with its center and shift (nosym=true, may cost more). "
                "Electrostatics remain 3D periodic."
            ),
            input_schema={"type": "object", **with_vasp_geometry(REQUEST.json_schema())},
            handler=md_engine_aimd_run,
            annotations={"readOnlyHint": False, "destructiveHint": False, "openWorldHint": False},
        ),
    ]


def md_engine_aimd_run(arguments):
    from pathlib import Path

    from chem_compute_md.aimd_local_run import local_aimd_run

    from servers.authorization import (
        AuthorizationTicketRootPolicyError,
        assert_no_reparse_path,
        resolve_project_root,
    )

    try:
        root = resolve_project_root(arguments["project_root"])
        assert_no_reparse_path(root, Path(arguments["project_root"]))
    except (AuthorizationTicketRootPolicyError, OSError, ValueError) as exc:
        return {"status": "blocked", "blockers": ["aimd_project_scope_invalid"], "diagnostic": str(exc)}
    def scoped(path):
        try:
            assert_no_reparse_path(root, path)
        except AuthorizationTicketRootPolicyError as exc:
            raise ValueError(str(exc)) from exc

    protocol = arguments.get("protocol")
    geometry = protocol.get("geometry") if isinstance(protocol, dict) else None
    source = None
    if isinstance(geometry, dict) and ("vasp_path" in geometry or "recovery_frame" in geometry):
        from servers.vasp_single_point import resolve_single_point

        try:
            arguments, source = resolve_single_point(arguments, root, scoped)
        except (OSError, ValueError) as exc:
            return {"status": "blocked", "blockers": ["vasp_geometry_invalid"], "diagnostic": str(exc)}
        if arguments is None:
            return source
    result = local_aimd_run(
        arguments | {"project_root": str(root)}, check_path=scoped,
        qe_source_mobility=(source or {}).get("qe_source_mobility"),
    )
    if source is not None:
        result["geometry_source"] = source
    # Keep the stored receipt and attempt-relative segment unchanged. Rebuild
    # the cross-attempt view only from the current, verified artifact list.
    result.pop("trajectory_ingest", None)
    if result.get("state") in {"finished", "stopped"} and result.get("ingest_segment"):
        attempt = Path(result["attempt_path"])
        namespace = attempt.parent.parent
        prefix = attempt.relative_to(namespace)
        result["trajectory_ingest"] = {
            "project_root": str(namespace),
            "segment": {
                key: str(prefix / value) if key == "path" or key.endswith("_path") else value
                for key, value in result["ingest_segment"].items()
            },
        }
        if upfs := result["ingest_segment"].get("qe_upf_paths"):
            result["trajectory_ingest"]["segment"]["qe_upf_paths"] = {
                name: str(prefix / value) for name, value in upfs.items()
            }
        if result["state"] == "finished":
            result["trajectory_ingest"]["segment"].setdefault(
                "expected_last_step", result["parsed_trajectory"]["last_native_step"]
            )
    return result


# The MD adapter is also loaded under a separate name by source checks. Keep the
# original implementation module and register the AIMD tool once per catalog.
_implementation._base_md_engine_tools = _base_tools
_implementation.tools = tools
sys.modules[__name__] = _implementation
