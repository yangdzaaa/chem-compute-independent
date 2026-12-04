"""Interrupt checkpoint publication without leaving a false completed stage."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import pytest

from chem_compute_core import file_output

MODULES = (
    "chem_compute_campaign.adsorption_screening_workflow",
    "chem_compute_campaign.specialized_vasp_workflow",
)


def invocation(root: Path, stage: str = "candidate-01") -> SimpleNamespace:
    return SimpleNamespace(
        project_root=str(root),
        workflow_id="workflow.checkpoint-recovery",
        recipe_id="vasp.checkpoint-recovery.v1",
        stage=SimpleNamespace(stage_id=stage),
        attempt_id="attempt.checkpoint-recovery",
        handoffs=(),
    )


@pytest.mark.parametrize("module_name", MODULES)
@pytest.mark.parametrize("failure", ("write-error", "process-exit"))
def test_interrupted_checkpoint_never_publishes_partial_final_bytes(
    tmp_path, monkeypatch, module_name, failure
):
    evidence = tmp_path / "evidence"
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(evidence))
    module = importlib.import_module(module_name)
    first = invocation(tmp_path, "candidate-00")
    first_ref = module._save(first, {"candidate": "candidate-00", "energy_ev": -1.0})
    first_path = module._path(first, first.stage.stage_id)
    first_bytes, first_time = first_path.read_bytes(), first_path.stat().st_mtime_ns
    current = invocation(tmp_path)
    checkpoint = module._path(current, current.stage.stage_id)
    payload = {"candidate": "candidate-01", "energy_ev": -2.0, "coordinates": [0.1] * 1024}
    source = Path(__file__).resolve().parents[3]
    result = subprocess.run(
        [sys.executable, "-c", """
import importlib,json,os,sys
from pathlib import Path
from types import SimpleNamespace
from chem_compute_core import file_output
values=json.load(sys.stdin)
module=importlib.import_module(values['module'])
inv=SimpleNamespace(**values['invocation'])
inv.stage=SimpleNamespace(**inv.stage)
checkpoint=Path(values['checkpoint'])
failure=values['failure']
class InterruptedWrite:
    def __init__(self,stream): self.stream=stream
    def __getattr__(self,name): return getattr(self.stream,name)
    def __enter__(self): self.stream.__enter__(); return self
    def __exit__(self,*args): return self.stream.__exit__(*args)
    def write(self,data):
        self.stream.write(data[:len(data)//2])
        self.stream.flush()
        if failure=='process-exit': os._exit(77)
        raise OSError('injected checkpoint write interruption')
original_open=Path.open
def interrupted_open(path,mode='r',*args,**kwargs):
    stream=original_open(path,mode,*args,**kwargs)
    return InterruptedWrite(stream) if path==checkpoint and mode=='xb' else stream
Path.open=interrupted_open
original_temporary=file_output.tempfile.NamedTemporaryFile
def interrupted_temporary(*args,**kwargs):
    stream=original_temporary(*args,**kwargs)
    return InterruptedWrite(stream) if Path(kwargs['dir'])==checkpoint.parent else stream
file_output.tempfile.NamedTemporaryFile=interrupted_temporary
module._save(inv,values['payload'])
"""],
        input=json.dumps({
            "module": module_name,
            "invocation": {**vars(current), "stage": vars(current.stage)},
            "checkpoint": str(checkpoint), "payload": payload, "failure": failure,
        }),
        env={**os.environ, "PYTHONPATH": os.pathsep.join(
            str(path) for path in sorted((source / "packages").glob("*/src"))
        ), "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert result.returncode == (77 if failure == "process-exit" else 1), result.stderr
    if failure == "write-error":
        assert "injected checkpoint write interruption" in result.stderr
    assert not checkpoint.exists(), "an interrupted write exposed a final checkpoint"
    assert first_path.read_bytes() == first_bytes
    assert first_path.stat().st_mtime_ns == first_time
    ref = module._save(current, payload)
    assert json.loads(checkpoint.read_bytes()) == payload
    assert module._save(current, payload) == ref
    assert module._save(first, {"candidate": "candidate-00", "energy_ev": -1.0}) == first_ref


@pytest.mark.parametrize("module_name", MODULES)
def test_repeated_checkpoint_is_idempotent_and_different_candidate_is_rejected(
    tmp_path, monkeypatch, module_name
):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    module = importlib.import_module(module_name)
    inv = invocation(tmp_path)
    payload = {"candidate": "candidate-01", "energy_ev": -2.0}
    ref = module._save(inv, payload)
    path = module._path(inv, inv.stage.stage_id)
    before, timestamp = path.read_bytes(), path.stat().st_mtime_ns
    assert module._save(inv, payload) == ref
    with pytest.raises(ValueError, match="conflict"):
        module._save(inv, {**payload, "candidate": "candidate-02"})
    assert path.read_bytes() == before
    assert path.stat().st_mtime_ns == timestamp


@pytest.mark.parametrize("module_name", MODULES)
def test_completed_checkpoint_survives_cleanup_failure_and_repeated_delivery(
    tmp_path, monkeypatch, module_name
):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    module = importlib.import_module(module_name)
    inv = invocation(tmp_path)
    path = module._path(inv, inv.stage.stage_id)
    payload = {"candidate": "candidate-01", "energy_ev": -2.0}
    unlink = Path.unlink

    def failed_cleanup(staging, *args, **kwargs):
        if staging.parent == path.parent and staging.name.startswith(".chem-publish-"):
            raise OSError("injected staging cleanup failure after publication")
        return unlink(staging, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(Path, "unlink", failed_cleanup)
        with pytest.raises(OSError, match="injected staging cleanup failure"):
            module._save(inv, payload)
    assert json.loads(path.read_bytes()) == payload
    before, timestamp = path.read_bytes(), path.stat().st_mtime_ns
    ref = module._save(inv, payload)
    assert module._save(inv, payload) == ref
    assert path.read_bytes() == before and path.stat().st_mtime_ns == timestamp


@pytest.mark.parametrize("module_name", MODULES)
def test_concurrent_identical_checkpoint_deliveries_share_one_immutable_result(
    tmp_path, monkeypatch, module_name
):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    module = importlib.import_module(module_name)
    inv = invocation(tmp_path)
    path = module._path(inv, inv.stage.stage_id)
    payload = {"candidate": "candidate-01", "energy_ev": -2.0}
    barrier = Barrier(2)
    temporary = file_output.tempfile.NamedTemporaryFile

    def concurrent_temporary(*args, **kwargs):
        if Path(kwargs["dir"]) == path.parent:
            barrier.wait(timeout=10)
        return temporary(*args, **kwargs)

    monkeypatch.setattr(file_output.tempfile, "NamedTemporaryFile", concurrent_temporary)
    with ThreadPoolExecutor(max_workers=2) as executor:
        refs = list(executor.map(lambda _: module._save(inv, payload), range(2)))
    assert refs[0] == refs[1]
    assert json.loads(path.read_bytes()) == payload
    assert list(path.parent.iterdir()) == [path]
