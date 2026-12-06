"""Bounded task-owned subprocesses shared by local scientific adapters."""

from __future__ import annotations

import os
import signal
import subprocess
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path


def run_local_process(
    command: Sequence[str],
    *,
    timeout: float,
    input_text: str | None = None,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Reap this process and its children on timeout, including native QC workers."""
    with subprocess.Popen(
        list(command),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=cwd,
        env=env,
        start_new_session=os.name == "posix",
    ) as process:
        try:
            stdout, stderr = process.communicate(input_text, timeout=timeout)
        except BaseException:
            if os.name == "posix":
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
            process.communicate()
            raise
        return subprocess.CompletedProcess(list(command), process.returncode, stdout, stderr)


def local_science_environment(threads: int | None = None) -> dict[str, str]:
    environment = dict(os.environ)
    if threads is None:
        requested = environment.get("CHEM_MLIP_THREADS") or environment.get("OMP_NUM_THREADS") or "2"
        try:
            threads = int(requested)
        except ValueError as exc:
            raise ValueError("local_science_threads_must_be_positive_integer") from exc
    if type(threads) is not int or threads < 1:
        raise ValueError("local_science_threads_must_be_positive_integer")
    environment.update(
        {
            "OMP_NUM_THREADS": str(threads),
            "CHEM_MLIP_THREADS": str(threads),
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    return environment
