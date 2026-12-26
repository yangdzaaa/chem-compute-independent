"""The file attached to a numeric field must remain usable after native cleanup."""

import hashlib
import shutil
from pathlib import Path

import pytest
from chem_compute_core._ester import grid_generation
from chem_compute_core._ester.analysis_result_wire import cube_export_file
from chem_compute_ops.project_analysis import ProjectAnalysisService
from chem_compute_ops.project_file_store import ProjectFileStore

from chem_compute_core import multiwfn_backend

pytest_plugins = ("packages.chem_compute_ops.tests.test_project_application",)


@pytest.fixture()
def native_grid(application, monkeypatch):
    app, _, root, evidence = application
    files = ProjectFileStore(root, evidence, durable_store=app.durable_store)
    service = ProjectAnalysisService(files)
    (root / "original.molden").write_bytes(b"input")
    projects = []

    class Grid:
        def __init__(self, opened):
            self.work = Path(opened["workspacePath"]) / "owned"
            self.work.mkdir()
            projects.append(self.work)

        def generate(self, request):
            results = []
            for role in ("alpha", "beta"):
                path = self.work / role / "orbital.cub"
                path.parent.mkdir()
                data = role.encode()
                path.write_bytes(data)
                digest = hashlib.sha256(data).hexdigest()
                if request.get("bad_hash"):
                    digest = "f" * 64
                results.append(cube_export_file(path.name, path, digest))
            return {"artifacts": results}

        def close(self):
            shutil.rmtree(self.work)

    monkeypatch.setattr(grid_generation, "GridGenerationSession", Grid)
    monkeypatch.setattr(multiwfn_backend, "backend_identity", lambda: dict(
        configured=True, binary_sha256="a" * 64, settings_sha256="b" * 64, executable="fixture"
    ))
    request = dict(operation="multiwfn", family="grid", native_operation="generate",
                   source_path="original.molden", resources=dict(threads=1, memoryBudgetBytes=1024))
    return root, projects, service, request


def test_project_path_hash_and_cache_repair_survive_native_cleanup(native_grid):
    root, projects, service, request = native_grid
    outcome = service.execute(request)["result"]

    def verify(result):
        assert not projects[-1].exists()
        for role, item in zip(["alpha", "beta"], result["result"]["artifacts"], strict=True):
            reference = item["file"]
            path = reference["native_export_path"]
            assert not Path(path).is_absolute()
            data = (root / path).read_bytes()
            assert data == role.encode()
            assert hashlib.sha256(data).hexdigest() == reference["sha256"]
            assert any(file["path"] == path and file["sha256"] == reference["sha256"]
                       for file in result["artifacts"])

    verify(outcome)
    assert service.execute(request)["analysis_reused"] and len(projects) == 1
    old = root / outcome["result"]["artifacts"][0]["file"]["native_export_path"]
    old.write_bytes(b"preserve this changed artifact")
    rebuilt = service.execute(request)["result"]
    verify(rebuilt)
    assert len(projects) == 2 and old.read_bytes() == b"preserve this changed artifact"
    assert rebuilt["result"]["artifacts"][0]["file"]["native_export_path"] != str(old.relative_to(root))
    replay = service.execute(request)
    verify(replay["result"])
    assert replay["analysis_reused"] and len(projects) == 2


def test_mismatched_native_checksum_is_not_published(native_grid):
    root, _, service, request = native_grid
    with pytest.raises(ValueError, match="native_export"):
        service.execute({**request, "parameters": {"bad_hash": True}})
    assert not list(root.rglob("*.cub"))


def test_oversized_native_export_publishes_no_incomplete_project_folder(native_grid):
    root, _, service, request = native_grid
    # "beta" fits this store, "alpha" does not. Admission covers the complete set.
    service.files.max_file_bytes = 4
    with pytest.raises(ValueError, match="file_size_limit_exceeded"):
        service.execute({**request, "artifact_directory": "oversized"})
    assert not (root / "oversized").exists()


def test_file_source_cannot_label_an_unrelated_inline_geometry(native_grid):
    root, projects, service, request = native_grid
    for kind in ("structure", "grid-structure", "hirshfeld-cluster", "cube-pair"):
        with pytest.raises(ValueError, match="native_source_path_conflicts_with_descriptor"):
            service.execute({**request, "source_descriptor": {"kind": kind}})
    with pytest.raises(ValueError, match="native_wavefunction_revision_mismatch"):
        service.execute({**request, "source_descriptor": {"context": {"sourceRevision": "d" * 64}}})
    with pytest.raises(ValueError, match="native_source_context_invalid"):
        service.execute({**request, "source_descriptor": {"context": "unbound"}})
    original = {"name": "ref.cub", "project_path": "original.molden"}
    for update, reason in [
        ({"bytes": 6}, "size_mismatch"),
        ({"sourceRevision": "f" * 64}, "revision_mismatch"),
        ({"sourcePath": "other.cub"}, "conflicting_paths"),
        ({"path": "other.cub"}, "conflicting_paths"),
        (None, "requires_project_path"),
    ]:
        item = {**original, **update} if update else {"name": "ref.cub"}
        with pytest.raises(ValueError, match="native_material_" + reason):
            service.execute({**request, "parameters": {"attachments": [item]}})
    assert not projects and not list(root.rglob("*.cub"))
