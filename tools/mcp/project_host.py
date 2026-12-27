"""Compose MCP project ports without changing independent service defaults."""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import uuid
from dataclasses import replace
from functools import wraps
from pathlib import Path

from chem_compute_core.execution_mode import (
    ExecutionMode,
    active_execution_mode,
    normalize_execution_mode,
)
from chem_compute_core.runtime_support import JsonDict, run_process, run_remote_process
from mcp_profiles import PROJECT_FACADE_CONTRACT_VERSION

from chem_compute_ops import project_task_store


def native_application_result(action: str, arguments: JsonDict, *, executor, transfer) -> JsonDict | None:
    """Delegate native file workbench tasks to the ordinary project service.

    Advanced historical compiler/recovery paths keep their existing adapters.
    A task prepared by the shared service always returns to that same service,
    including when a later call originates from Codex instead of the browser.
    """
    plan = arguments.get("_project_preparation_plan") or {}
    adapter_version = str(plan.get("engine_adapter_version") or "")
    native_plan = adapter_version.startswith("chem.compute.")
    # Once a task has a saved plan, keep using the adapter that prepared it.
    # A repeated source_directory/input_path from the caller must not silently
    # switch an older project task to the native workbench on submit/collect.
    native_aimd_collection = action == "collect" and bool(arguments.get("aimd_run_id"))
    native = native_plan or native_aimd_collection or (
        not plan and bool(arguments.get("source_directory") or arguments.get("input_path"))
    )
    if not native:
        return None
    mode = active_execution_mode() or normalize_execution_mode(arguments.get("execution_mode"))
    if mode is ExecutionMode.CONTROLLED:
        return {"contract_version": PROJECT_FACADE_CONTRACT_VERSION, "action": action,
            "engine": arguments.get("engine", ""), "status": "blocked",
            "blockers": ["native_project_workbench_requires_assist_or_reproducible"],
            "execution_mode": mode.value, "run_id": str(arguments.get("run_id") or "project." + uuid.uuid4().hex),
            "execution_allowed": False, "execute_requested": arguments.get("execute") is True,
            "can_promote_to_success": False}
    from chem_compute_campaign.project_workbench import build_project_engines
    from chem_compute_ops.project_application import ProjectApplication
    from chem_compute_ops.project_execution import ProjectExecutionRuntime

    root = str(arguments.get("project_root") or os.environ.get("CHEM_COMPUTE_PROJECT_ROOT") or Path.cwd())
    runtime = ProjectExecutionRuntime(executor=executor, transfer=transfer)
    application = ProjectApplication(root, engines=build_project_engines(runtime))
    return application.execute_action(action, {**arguments, "execution_mode": mode.value})


def shared_project_action(action: str, arguments: JsonDict, *, executor, transfer) -> JsonDict:
    """Run a project action through the shared application boundary.

    Native project tasks use ``ProjectApplication`` directly. Historical and
    specialized tasks retain their existing MCP adapters, composed here so
    background workers do not import the MCP entry module themselves.
    """
    native = native_application_result(action, arguments, executor=executor, transfer=transfer)
    if native is not None:
        return native
    if action == "prepare":
        from mcp_project_preparation import chem_compute_project_prepare

        return chem_compute_project_prepare(arguments)
    if action == "status":
        from mcp_project_observation import chem_compute_project_status

        return chem_compute_project_status(arguments)
    if action == "submit":
        from mcp_project_submission import chem_compute_project_submit

        return chem_compute_project_submit(arguments)
    if action in {"collect", "analyze"}:
        from mcp_project_results import chem_compute_project_analyze, chem_compute_project_collect

        handler = chem_compute_project_collect if action == "collect" else chem_compute_project_analyze
        return handler(arguments)
    raise ValueError(f"unsupported project action: {action}")


def _thread_identity():
    return importlib.import_module("project_background").current_sdk_monitor_thread()


def _register_monitor(arguments, result):
    return importlib.import_module("project_background").register_submission_monitor(arguments, result)


def _engine_tools(executor, *, facade=None):
    return importlib.import_module("project_vasp").project_vasp_tools(executor, facade=facade)


def _monitor_action(arguments):
    """Run the one-shot project monitor through the ordinary application service."""
    from chem_compute_campaign.project_workbench import build_project_engines
    from chem_compute_ops.project_application import ProjectApplication
    from chem_compute_ops.project_execution import ProjectExecutionRuntime

    root = arguments.get("project_root") or os.environ.get("CHEM_COMPUTE_PROJECT_ROOT") or Path.cwd()
    runtime = ProjectExecutionRuntime(executor=run_remote_process, transfer=run_process)
    application = ProjectApplication(root, engines=build_project_engines(runtime), executor=run_remote_process)
    return application.call("monitor", arguments)


def _monitor_engine(arguments):
    """Read local MD evidence through the existing native receipt readers."""
    if str(arguments.get("engine") or "md").lower() != "md":
        return {"status": "blocked", "blockers": ["project_monitor_engine_not_supported"]}
    if "openmm_seeds" in arguments:
        return _monitor_openmm_checkpoints(arguments)
    run_id = arguments.get("aimd_run_id")
    if not run_id:
        return {"status": "blocked", "blockers": ["aimd_run_id_required"]}
    from mcp_tool_registry import build_tools, dispatch_tools

    status_reader = dispatch_tools("md-engine", build_tools)["md_engine_aimd_run"].handler
    return status_reader({
        "operation": "status",
        "project_root": arguments["project_root"],
        "run_id": run_id,
        "attempt": int(arguments.get("aimd_attempt") or 1),
    })


def _monitor_openmm_checkpoints(arguments):
    from chem_compute_md.openmm_run import OpenMMProtocol, _read_record
    from chem_compute_ops.project_authorization import assert_no_reparse_path

    root = Path(arguments["_openmm_evidence_root"])
    directory = root / "openmm" / arguments["task_id"]
    previous = arguments["_openmm_identities"]
    identities = dict(previous)
    rows = []

    def checked_record(folder, identity, start, stop, names):
        path = folder / "record.json"
        assert_no_reparse_path(root, path)
        if not path.is_file() or path.stat().st_size > 65_536:
            raise ValueError(f"OpenMM segment record missing, invalid or over 64 KiB at {folder.name}")
        for name in names:
            path = folder / name
            assert_no_reparse_path(root, path)
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"OpenMM output missing or empty at {folder.name}/{name}")
        return _read_record(folder, identity, start, stop)

    for seed in arguments["openmm_seeds"]:
        seed_directory = directory / f"seed-{seed}"
        row = {"seed": seed}
        rows.append(row)
        try:
            warmup = seed_directory / "equilibrated"
            start_path = warmup / "record.json"
            assert_no_reparse_path(root, start_path)
            if not start_path.is_file():
                if str(seed) in previous or any(seed_directory.glob("production-*")):
                    raise ValueError("OpenMM equilibration checkpoint missing")
                row["status"] = "unknown"
                continue
            with start_path.open("rb") as stream:
                data = stream.read(65_537)
            if len(data) > 65_536:
                raise ValueError("OpenMM equilibration record exceeds 64 KiB")
            identity = json.loads(data)["identity"]
            if identity.get("seed") != seed:
                raise ValueError("OpenMM seed identity mismatch")
            protocol = OpenMMProtocol.model_validate(identity["protocol"])
            digest = hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
            if str(seed) in previous and digest != previous[str(seed)]:
                raise ValueError("OpenMM input identity changed")
            first = protocol.nvt_steps + protocol.npt_steps
            final = first + protocol.production_steps
            start = checked_record(warmup, identity, None, first, ("state.chk",))
            identities[str(seed)] = digest
            existing_names = {entry.name for entry in seed_directory.iterdir()}
            present = [
                step for step in range(first + protocol.segment_steps, final + 1, protocol.segment_steps)
                if f"production-{step:09}" in existing_names
            ]
            if present and present[-1] != first + len(present) * protocol.segment_steps:
                raise ValueError("OpenMM production segments contain a gap")
            latest_step = present[-1] if present else first
            latest = start
            unchecked = []
            parent = start["files"]["state.chk"]
            for step in present:
                latest_directory = seed_directory / f"production-{step:09}"
                latest = checked_record(
                    latest_directory,
                    identity, step - protocol.segment_steps, step,
                    ("state.chk", "trajectory.trr", "thermo.tsv"),
                )
                if "parent_checkpoint_sha256" not in latest:
                    unchecked.append(step)
                elif latest["parent_checkpoint_sha256"] != parent:
                    raise ValueError(f"OpenMM checkpoint parent mismatch at {latest_directory.name}")
                parent = latest["files"]["state.chk"]
            if present:
                row["outputs"] = {name: {"path": str(latest_directory / name), "sha256": digest}
                                  for name, digest in latest["files"].items()}
            row.update(
                status="completed" if latest_step == final else "partial",
                last_step=latest_step,
                last_time_ps=latest_step * protocol.dt_ps,
                checkpoint_sha256=latest["files"]["state.chk"],
                production_segment_verified=bool(present),
                checkpoint_chain={
                    "status": "unrecorded_parents" if unchecked else "verified_parents",
                    "unverified_parent_end_steps": unchecked,
                    "bitwise_continuation_verified": False,
                },
            )
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            row.update(status="output_unverified", diagnostic=str(exc))

    states = {row["status"] for row in rows}
    status = states.pop() if len(states) == 1 else "partial"
    return {
        "status": status,
        "local_process_status": "unknown",
        "local_terminal_confirmed": False,
        "output_dir": str(directory),
        "replicas": rows,
        "output_available": any(row.get("production_segment_verified") for row in rows),
        "progress": {"latest_valid_step": rows[0].get("last_step")} if len(rows) == 1 else {},
        "blockers": ["openmm_checkpoint_unverified"]
        if any(row["status"] == "output_unverified" for row in rows) else [],
        "monitor_snapshot": {"source": "openmm_native_checkpoints", "replicas": rows, "identities": identities},
        "_skip_monitor_record": not identities,
    }


def _layout_operations():
    module = importlib.import_module("project_layout_migration")
    return module.inventory, module.organize_project


def _vasp_recovery_constraints(poscar, policy, *, scratch, execute):
    from chem_compute_core.file_output import write_new_bytes
    from servers.vasp_input_compiler import apply_selective_dynamics_policy_to_poscar

    write_new_bytes(scratch / "POSCAR", poscar)
    return apply_selective_dynamics_policy_to_poscar(
        poscar, policy, execute_vaspkit=execute, working_directory=scratch,
    )


def _recover_geometry(arguments, source, record, executor):
    plan = record.get("preparation_plan") or {}
    # Generated Gaussian bundles predate native preparation plans. Their
    # collected logs and original inputs still carry the hashes required by
    # the molecular recovery port.
    molecular = (
        source.get("engine") == "gaussian" and arguments.get("recovery_mode") == "final_geometry"
    )
    if molecular or str(plan.get("engine_adapter_version") or "").startswith("chem.compute."):
        from chem_compute_campaign.project_workbench import build_project_engines
        from chem_compute_ops.project_application import ProjectApplication
        from chem_compute_ops.project_execution import ProjectExecutionRuntime
        from servers.structure_poscar import strip_poscar_velocity_block

        runtime = ProjectExecutionRuntime(
            executor=executor, recovery_constraints=_vasp_recovery_constraints,
            recovery_constraint_geometry=strip_poscar_velocity_block,
        )
        application = ProjectApplication(source["project_root"], engines=build_project_engines(runtime), executor=executor)
        return application.recover_geometry(arguments, source, record)
    if "selective_dynamics_policy" in arguments:
        raise ValueError("vaspkit_recovery_requires_collected_native_vasp_task")
    return importlib.import_module("project_vasp").recover_remote_geometry(
        arguments, source, record, executor
    )



def mcp_task_integrations():
    return project_task_store.TaskIntegrations(
        thread_identity=_thread_identity,
        register_monitor=_register_monitor,
        monitor_action=_monitor_action,
        monitor_engine=_monitor_engine,
        engine_tools=_engine_tools,
        layout_operations=_layout_operations,
        recover_geometry=_recover_geometry,
    )


def bind_mcp_task_integrations(handler):
    """Bind only the MCP invocation; preserve function names for legacy action inference."""
    @wraps(handler)
    def call(arguments):
        with project_task_store.task_integrations_scope(mcp_task_integrations()):
            return handler(arguments)
    return call


def project_task_call(handler, *, action_name=None):
    return bind_mcp_task_integrations(
        project_task_store.project_task_call(handler, action_name=action_name)
    )


def project_task_tools(executor, *, facade=None):
    from chem_compute_ops.project_task_catalog import project_task_tools as catalog

    with project_task_store.task_integrations_scope(mcp_task_integrations()):
        tools = catalog(executor, facade=facade)
    return [replace(tool, handler=bind_mcp_task_integrations(tool.handler)) for tool in tools]
