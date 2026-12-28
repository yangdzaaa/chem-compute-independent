"""Opt-in, source-only coverage for MCP fixtures that cannot rely on atexit."""

import os
import runpy
import sys
from pathlib import Path
from uuid import uuid4

from coverage import Coverage, CoverageData


def _start() -> None:
    root = Path(__file__).resolve().parents[3]
    directory = Path(os.environ["CHEM_COMPUTE_TEST_MCP_COVERAGE_DIR"])
    if (
        not directory.is_absolute()
        or not directory.is_dir()
        or directory.resolve().is_relative_to(root)
    ):
        raise ValueError("MCP coverage requires an existing absolute directory outside the checkout")
    path = str(directory / f".coverage.{uuid4().hex}")
    coverage = Coverage.current()
    if coverage is None:
        coverage = Coverage(
            config_file=False,
            data_file=path,
            include=[str(root / "tools/mcp/*"), str(root / "packages/*/src/*")],
        )
        coverage.start()
        flush = coverage.save
    else:
        # patch=subprocess may have started measurement before this bootstrap.
        # Keep its include/omit rules and use only one tracer.
        snapshot = CoverageData(basename=path)

        def save_snapshot() -> None:
            snapshot.update(coverage.get_data())
            snapshot.write()

        flush = save_snapshot
    sys.path.insert(0, str(root / "tools/mcp"))
    from mcp_sdk_requests import _handle_sdk_call_tool

    # Only observe the final return, not coroutine suspension. Save before
    # the client can receive the reply and send SIGKILL. No handler replacement.
    monitor = sys.monitoring
    tool = monitor.PROFILER_ID
    monitor.use_tool_id(tool, "mcp-test-coverage")
    monitor.register_callback(tool, monitor.events.PY_RETURN, lambda *_: flush())
    monitor.set_local_events(tool, _handle_sdk_call_tool.__code__, monitor.events.PY_RETURN)


if __name__ in {"<run_path>", "__main__"}:
    _start()

if __name__ == "__main__":
    entry = Path(__file__).resolve().parents[3] / "tools/mcp/chem_mcp_server.py"
    runpy.run_path(str(entry), run_name="__main__")
