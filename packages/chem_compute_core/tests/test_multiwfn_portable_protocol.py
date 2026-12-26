"""Protocol replay only: no native executable or numerical qualification."""
from __future__ import annotations

import hashlib
import importlib
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from chem_compute_core.multiwfn_backend import capabilities, run


def test_discovery_does_not_execute_unconfigured_candidate(tmp_path, monkeypatch):
    import os

    name = "Multiwfn.exe" if os.name == "nt" else "Multiwfn"
    binary = tmp_path / name
    binary.write_bytes(b"never execute")
    binary.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("CHEM_COMPUTE_MULTIWFN_EXECUTABLE", raising=False)
    assert capabilities()["path_candidate"]
    assert run({},workspace=tmp_path)["blockers"] == ["multiwfn_executable_not_configured"]
    assert capabilities(name)["execution_available"]
    assert run({},workspace=tmp_path,executable=str(tmp_path/"missing"))["blockers"] == ["multiwfn_executable_missing"]
    if os.name!="nt":
        binary.chmod(0o600)
        assert capabilities(str(binary))["configuration_error"]=="multiwfn_executable_not_executable"


@pytest.mark.parametrize("family", ["interaction", "hirshfeld"])
def test_native_owned_source_uses_basename_in_long_workspace(tmp_path, monkeypatch, family):
    from chem_compute_core._ester import surface_analysis
    from chem_compute_core._ester.hirshfeld_session import HirshfeldAnalysisSession
    from chem_compute_core._ester.interaction_analysis import InteractionAnalysisSession

    executable = tmp_path / "Multiwfn"
    executable.write_bytes(b"protocol fixture")
    executable.chmod(0o700)
    (tmp_path / "settings.ini").write_text(
        "nthreads=1\nRDG_maxrho=0.1\nIRI_rhocut=0\nuservar=0\natomdenscut=0\n"
        "expcutoff=0\nispecial=0\nigenP=1\naug3D=4\nvdwrfile=none\n"
    )
    root = tmp_path / ("deep" * 22) / ("output" * 14)
    xyz = [(0.0, 0.0, 0.0), (0.0, 0.0, 1.0)]
    context = dict(sourceId="molecule", sourceRevision="revision", generation=0, jobIndex=None, sourceFrameIndex=0)
    if family == "interaction":
        source = dict(kind="structure", context=context, structure={"atoms": [
            dict(element="H", x=x, y=y, z=z) for x, y, z in xyz
        ]})
        factory = InteractionAnalysisSession
    else:
        source = dict(kind="hirshfeld-cluster", context=context, cluster={
            "kind": "finite-cluster", "coordinateUnit": "angstrom", "completeFiniteCluster": True,
            "sourceId": "molecule", "sourceRevision": "revision",
            "atoms": [
                dict(element="H", sourceIndex=i, stableId=f"atom{i}", position=list(coords))
                for i, coords in enumerate(xyz, 1)
            ],
        })
        factory = HirshfeldAnalysisSession
    launches = []

    def launch(argv, *, cwd, **kwargs):
        assert argv == [str(executable), "source.xyz"]
        owned = cwd / argv[1]
        assert owned.is_relative_to(root) and len(str(owned)) >= 240
        assert owned.read_text().splitlines()[-2:] == ["H 0 0 0", "H 0 0 1"]
        launches.append(owned)
        banner = f"Version fixture\nNumber of parallel threads: 1\n{surface_analysis.MAIN_MENU}\n"
        return SimpleNamespace(pid=1234, poll=lambda: 0, stdin=BytesIO(), stdout=BytesIO(banner.encode()))

    monkeypatch.setattr(surface_analysis, "start_multiwfn", launch)
    monkeypatch.setattr(surface_analysis, "_windows_owned_job", lambda *args: None)
    session = factory(dict(sessionId="test", source=source, workspacePath=str(root), executable=str(executable),
                           resources={"threads": 1, "memoryBudgetBytes": 128 * 1024**2}))
    try:
        native = session._spawn("fixture") if family == "interaction" else session._spawn()
        assert native.backend["version"] == "fixture"
        assert len(launches) == 1
    finally:
        session.close()


def test_windows_backend_request_source_resources_and_native_artifact_replay(tmp_path, monkeypatch):
    from chem_compute_core._ester import wavefunction_analysis as native

    executable = tmp_path / "Multiwfn.exe"
    executable.write_bytes(b"protocol fixture; never executed")
    executable.chmod(0o700)
    (tmp_path / "settings.ini").write_text("nthreads= 2\n")
    source = tmp_path / "source.fchk"
    source.write_text("owned immutable source")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    calls = []
    def replay(request, progress=None, evidence_callback=None):
        calls.append(request)
        assert request["sourceRevision"] == digest
        assert request["resources"]["threads"] == 2
        assert request["request"] == {"kind": "charges", "method": "mulliken"}
        # Native capture leaves the exact worker files for the host. The same
        # transcript must not be archived again under a random worker prefix.
        work = Path(request["workspacePath"]) / "numerical-worker"
        work.mkdir()
        transcript = "replayed original protocol transcript\r\n"
        (work / "native-output.txt").write_bytes(transcript.encode())
        (work / "source.chg").write_bytes(b"H 0 0 0 0")
        evidence_callback({"nativeOutput": transcript, "files": {"source.chg": "H 0 0 0 0"}})
        return {"unit": "e", "sum": 0, "atoms": [{"sourceIndex": 1, "value": 0}]}
    monkeypatch.setattr(native, "analyze", replay)
    result = run({"family": "wavefunction", "source": {"kind": "wavefunction", "sourcePath": str(source), "sourceRevision": digest},
        "parameters": {"kind": "charges", "method": "mulliken"}, "resources": {"threads": 2, "memoryBudgetBytes": 128*1024**2}},
        workspace=tmp_path / "workspace", executable=str(executable))
    assert len(calls) == 1 and result["status"] == "analyzed"
    assert result["scientific_qualification_passed"] is False
    assert len(result["native_artifact_paths"]) == 2
    assert {Path(path).read_bytes() for path in result["native_artifact_paths"]} == {
        b"H 0 0 0 0", b"replayed original protocol transcript\r\n",
    }
    assert result["binary_sha256"] == hashlib.sha256(executable.read_bytes()).hexdigest()


@pytest.mark.parametrize(("family", "module", "class_name", "operation"), [
    ("surface", "surface_analysis", "SurfaceAnalysisSession", "analyze"),
    ("grid", "grid_generation", "GridGenerationSession", "generate"),
    ("interaction", "interaction_analysis", "InteractionAnalysisSession", "generate"),
    ("hirshfeld", "hirshfeld_session", "HirshfeldAnalysisSession", "analyze"),
    ("excitation", "excitation_analysis", "ExcitationAnalysisService", "run"),
    ("reactivity", "reactivity_analysis", "ReactivityAnalysisService", "run"),
])
def test_all_native_family_adapters_close_sessions_and_bind_context(tmp_path, monkeypatch, family, module, class_name, operation):
    executable = tmp_path / "Multiwfn.exe"
    executable.write_bytes(b"not executed")
    executable.chmod(0o700)
    source = tmp_path / "source.molden"
    source.write_text("immutable protocol fixture")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    events = []
    class Session:
        def __init__(self, request):
            events.append(("init", request))
        def handle(self, request):
            events.append((request["command"], request))
            return {"value": 1}
        def analyze(self, request):
            events.append(("analyze", request))
            return {"value": 1}
        def generate(self, request):
            events.append(("generate", request))
            return {"value": 1}
        def close(self):
            events.append(("closed", None))
    monkeypatch.setattr(importlib.import_module('chem_compute_core._ester.' + module), class_name, Session)
    descriptor = {"kind": "wavefunction", "sourcePath": str(source), "sourceRevision": digest}
    if family == "hirshfeld":
        descriptor = {"kind": "hirshfeld-cluster", "sourceRevision": digest, "cluster": {"atoms": []}}
    result = run({"family": family, "operation": operation, "source": descriptor, "parameters": {},
        "resources": {"threads": 1, "memoryBudgetBytes": 128 * 1024**2}}, workspace=tmp_path / "work", executable=str(executable))
    assert result["status"] == "analyzed"
    assert events[-1][0] == "closed"
    request = next(value for event, value in events if event == operation)
    if family == "reactivity":
        assert "stamp" in request
    stamp = request.get('request', request)['stamp']
    assert stamp["sourceRevision"] == digest and stamp["jobIndex"] is None
