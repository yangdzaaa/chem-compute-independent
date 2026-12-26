"""Prepare a fresh hub-live fixture through the worktree's stdio MCP server."""

import argparse
import json
import os
import sys
from itertools import count
from pathlib import Path

import jsonschema


def main() -> None:
    parser = argparse.ArgumentParser()
    for key in ("runtime", "project", "evidence"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--task", required=True)
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    evidence = args.evidence.resolve(strict=True)
    runtime = args.runtime.resolve(strict=True)
    if (
        not project.is_relative_to(evidence.parent)
        or project.parent.name not in {"agent-a", "agent-b"}
        or not project.parent.parent.name.startswith("ui-")
        or project.name != "project"
        or (project / "water.gjf").is_symlink()
        or not (project / "water.gjf").is_file()
    ):
        raise ValueError("Expected a fresh hub-live water fixture")
    sys.path.insert(0, str(runtime / "packages/chem_compute_core/tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

    for key in ("CHEM_COMPUTE_TASK_AUTHORITY_DSN", "CHEM_COMPUTE_AUTHORITY_DB"):
        os.environ.pop(key, None)
    process = start_mcp_server(
        "compute",
        env_overrides={
            "CHEM_COMPUTE_PROJECT_ROOT": str(project),
            "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence),
        },
    )
    ids = count(2)

    def call(action, **kwargs):
        tool = "chem_compute_project_" + action
        schema = call_mcp_tool(
            process,
            "chem_compute_list_tools",
            {
                "server": "compute",
                "tool": tool,
                "detail": "full",
            },
            next(ids),
        )["tools"][0]["inputSchema"]
        arguments = {"project_root": str(project), **kwargs}
        jsonschema.validate(arguments, schema)
        return call_mcp_tool(process, tool, arguments, next(ids))

    try:
        initialize_mcp(process)
        if call("tasks")["total"]:
            raise RuntimeError("Expected a new project without tasks")
        result = call(
            "prepare",
            task_id=args.task,
            engine="gaussian",
            input_path="water.gjf",
            backend="local",
            live_probe=False,
            execute=True,
            receipt_detail="full",
        )
        (task,) = call("tasks")["tasks"]
        if (
            task["task_id"] != args.task
            or task["stage"] != "prepared"
            or result["can_submit"]
            or result["prepare_stages"]["remote_inputs_staged"]
        ):
            raise RuntimeError("Expected local preparation only")
        print(
            json.dumps(
                {
                    "task_id": task["task_id"],
                    "status": result["status"],
                    "jobs": task["job_ids"],
                    "project_root": result["project_root"],
                    "input_identity": result["input_identity"],
                }
            )
        )
    finally:
        process.terminate()
        process.wait()


if __name__ == "__main__":
    main()
