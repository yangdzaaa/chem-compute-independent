from __future__ import annotations

import json
import sys

import pytest
from chem_compute_core.local_process import local_science_environment, run_local_process


@pytest.mark.parametrize(
    ("explicit", "parent", "project", "expected"),
    [(None, None, None, 2), (None, "1", None, 1), (None, "4", "1", 1), (1, "4", "3", 1)],
)
def test_science_thread_budget_reaches_child(monkeypatch, explicit, parent, project, expected):
    for name, value in (("OMP_NUM_THREADS", parent), ("CHEM_MLIP_THREADS", project)):
        monkeypatch.delenv(name, raising=False)
        if value is not None:
            monkeypatch.setenv(name, value)
    environment = local_science_environment(threads=explicit)
    child = run_local_process(
        [sys.executable, "-c", "import os,json;print(json.dumps(dict(os.environ)))"],
        timeout=10, env=environment,
    )
    actual = json.loads(child.stdout)
    assert child.returncode == 0
    assert actual["OMP_NUM_THREADS"] == str(expected)
    assert actual["CHEM_MLIP_THREADS"] == str(expected)
    assert actual["OPENBLAS_NUM_THREADS"] == "1"


@pytest.mark.parametrize("threads", [0, -1, True, 1.5])
def test_invalid_explicit_thread_budget_is_rejected(threads):
    with pytest.raises(ValueError, match="local_science_threads"):
        local_science_environment(threads=threads)
