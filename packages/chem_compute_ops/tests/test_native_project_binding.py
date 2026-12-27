"""Real file-store handoff, with isolated task and reader records."""

import hashlib
import json
from pathlib import Path

import pytest
from chem_compute_ops.project_analysis import ProjectAnalysisService
from chem_compute_ops.project_file_store import ProjectFileStore
from chem_compute_ops.project_plots import ProjectPlotService
from packages.chem_compute_core.tests.test_ester_excitation_identity import MOLDEN
from packages.chem_compute_core.tests.test_ester_grid_surface import RAW

from chem_compute_core import multiwfn_backend

pytest_plugins = ("packages.chem_compute_ops.tests.test_project_application",)


def task(label, digest):
    data = {"atomcoords": [[[0, 0, 0]]], "vibfreqs": [1000], "vibirs": [3]}
    return dict(task_id=label, calculation_id="calc." + label, analysis_id="analysis." + label,
                context={"engine": "orca"}, operation_results={"analyze": {
                    "task_id": label, "output_identity": {"run.out": {"sha256": digest}},
                    "analysis_result": {"source_sha256": digest, "engine": "orca",
                                        "log_scope": {"segment_index": 2}, "cclib": {"data": data}},
                }})


@pytest.fixture()
def handoff(application):
    app, _, root, evidence = application
    files = ProjectFileStore(root, evidence, durable_store=app.durable_store)
    path = root / "run.out"
    path.write_bytes(b"verified record")
    records = {key: task(key, hashlib.sha256(path.read_bytes()).hexdigest()) for key in ("a", "b")}
    return ProjectAnalysisService(files, read_task=records.get), path, records


@pytest.mark.parametrize("mismatch", ["task", "return", "engine", "segment", "result", "hash", "artifact"])
def test_task_selection_disallows_mixed_analysis_records(handoff, mismatch):
    service, path, records = handoff
    args = dict(operation="from_task", task_id="a", output_path="blocked.json")
    result = records["a"]["operation_results"]["analyze"]
    if mismatch == "task":
        records["a"] = records["b"]
    if mismatch == "return":
        result["task_id"] = "b"
    if mismatch == "engine":
        args["engine"] = "gaussian"
    if mismatch == "segment":
        args["segment_index"] = 0
    if mismatch == "result":
        result["calculation_id"] = "calc.b"
    if mismatch == "hash":
        result["analysis_result"]["source_sha256"] = "f" * 64
    if mismatch == "artifact":
        records["a"]["output_identity"] = {"run.out": {"sha256": "d" * 64}}
    with pytest.raises(ValueError, match="task_"):
        service.execute(args)
    assert not (path.parent / "blocked.json").exists()


def test_identity_is_checked_before_cache_and_data_projection_does_not_edit_the_task(handoff, monkeypatch):
    service, path, records = handoff
    analyzed = records["a"]["operation_results"]["analyze"]["analysis_result"]
    analyzed["family_evidence"] = {"counterpoise_detected": True}
    analyzed["printed_electronic"] = {"homo": -1}
    original = json.dumps(records)
    first = service.execute(dict(operation="from_task", task_id="a", engine="orca", segment_index=2))["result"]
    assert first["data"]["energy_scope"] == "fragment_or_layer"
    assert json.dumps(records) == original
    analyzed.pop("family_evidence")
    before = json.dumps(records)
    service.execute(dict(operation="from_task", task_id="a"))
    assert json.dumps(records) == before

    calls = []
    monkeypatch.setattr(multiwfn_backend, "backend_identity", lambda: {"configured": True})

    def run(request, **kwargs):
        calls.append(request["source"]["projectTask"])
        return {"status": "analyzed", "analysis_id": "native." + str(len(calls)),
                "result": {"value": len(calls)}}

    monkeypatch.setattr(multiwfn_backend, "run", run)
    args = dict(operation="multiwfn", family="wavefunction", source_path=path.name)
    a = service.execute(dict(args, task_id="a"))["result"]
    b = service.execute(dict(args, task_id="b"))["result"]
    assert a["analysis_id"] != b["analysis_id"]
    assert a["project_task"]["task_id"] == "a" and b["project_task"]["task_id"] == "b"
    assert service.execute(dict(args, task_id="a"))["analysis_reused"]
    path.write_bytes(b"new revision")
    with pytest.raises(ValueError, match="task_output_identity_mismatch"):
        service.execute(dict(args, task_id="a"))
    with pytest.raises(ValueError, match="task_required"):
        service.execute(dict(args, task_id="missing"))
    assert len(calls) == 2


def test_profile_keeps_producer_independent_of_cube_reader(handoff):
    service, path, records = handoff

    class Fields:
        def read_field(self, file, stream, **options):
            return dict(path=file, engine="gaussian", format="gaussian_cube", parser_version="cube-v1",
                        source_sha256=hashlib.sha256(stream.read()).hexdigest(), dimensions=[2, 2, 2],
                        values=list(range(8)), origin=[0, 0, 0], unit="arb.", component="scalar",
                        step_vectors=[[1, 0, 0], [0, 1, 0], [0, 0, 1]])

    service.field_registry = Fields()
    args = dict(operation="profile", field_path=path.name,
                parameters=dict(start=[0, 0, 0], end=[1, 1, 1], samples=3))
    with pytest.raises(ValueError, match="field_source"):
        service.execute(dict(args, grid={"source_sha256": "a" * 64}))
    unknown = service.execute(dict(args, plot_path="unbound.plot.json"))["result"]
    plot, _ = ProjectPlotService(service.files).load(unknown["plot"]["path"])
    assert plot.datasets[0].source.engine is None
    assert plot.datasets[0].source.parser_contract == "cube-v1"
    selected = service.execute(dict(args, task_id="a", plot_path="bound.plot.json"))["result"]
    plot, _ = ProjectPlotService(service.files).load(selected["plot"]["path"])
    assert plot.datasets[0].source.engine == "orca"
    assert plot.datasets[0].source.task_id == "a" and plot.datasets[0].source.calculation_id == "calc.a"
    assert plot.datasets[0].source.task_analysis_id == "analysis.a"
    assert plot.datasets[0].source.parser_contract == "cube-v1"
    assert selected["plot"]["figure_identity"] != unknown["plot"]["figure_identity"]
    with pytest.raises(ValueError, match="task_output_identity_mismatch"):
        records["b"]["operation_results"]["analyze"]["output_identity"]["run.out"]["sha256"] = "d" * 64
        service.execute(dict(args, task_id="b"))


def test_crosscheck_cannot_silently_discard_an_explicit_task(handoff):
    service, _, _ = handoff
    with pytest.raises(ValueError, match="task"):
        service.execute(dict(operation="multiwfn", family="crosscheck", task_id="missing",
                             parameters={"sources": [{"path": "run.out"}]}))


def test_restricted_grid_is_not_an_unmasked_scalar_field(handoff):
    service, _, _ = handoff
    grid = dict(dimensions=[2, 2, 2], origin=[0] * 3, unit="a.u.", values=[0] * 8,
                step_vectors=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                validDomain=dict(kind="node-mask", mask=[1] * 7 + [0]))
    with pytest.raises(ValueError, match="restricted"):
        service.execute(dict(operation="integrate", grid=grid))


def test_converter_returns_only_verified_published_identity(handoff, monkeypatch):
    from chem_compute_core import runtime_support

    service, path, _ = handoff
    path.rename(path.with_suffix(".gbw"))
    source = path.with_suffix(".gbw")
    monkeypatch.setenv("CHEM_COMPUTE_ORCA_2MKL_EXECUTABLE", str(source))
    reference = source.parent / "reference.molden"
    reference.write_text(MOLDEN)
    linked = True

    def convert(**kwargs):
        output = Path(kwargs["expected_outputs"][0])
        if linked:
            output.symlink_to(reference)
        else:
            output.write_bytes(reference.read_bytes())
        return {"exit_code": 0}

    monkeypatch.setattr(runtime_support, "run_process", convert)
    args = dict(operation="convert_wavefunction", engine="orca", task_id="a",
                source_path=source.name, output_path="bound.molden")
    assert service.execute(args)["status"] == "blocked"
    assert not (source.parent / args["output_path"]).exists()
    linked = False
    result = service.execute(args)
    inspected = result["wavefunction"]
    assert inspected["sourceName"] == inspected["sourcePath"] == args["output_path"]
    assert inspected["sourceSha256"] == result["artifact"]["sha256"]
    assert result["project_task"]["task_id"] == "a"
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="task_output_identity_mismatch"):
        service.execute(args)


def test_hirshfeld_cache_tracks_selected_radial_references(handoff, monkeypatch, tmp_path):
    service, path, _ = handoff
    original = path.with_suffix(".molden")
    original.write_text(MOLDEN)
    backend = tmp_path / "fixture"
    backend.mkdir()
    radial = backend / "atmrad"
    radial.mkdir()
    neutral = radial / "H_0.rad"
    grid = "4\n0.000061075260 1\n0.000244330883 0.8\n0.000549856433 0.6\n0.000977801287 "
    neutral.write_text(grid + "0.1\n")
    monkeypatch.setattr(multiwfn_backend, "backend_identity", lambda: dict(
        configured=True, executable=str(backend / "multiwfn"), binary_sha256="a" * 64, settings_sha256="b" * 64))
    calls = []

    def run(request, **kwargs):
        calls.append(neutral.read_bytes() if neutral.exists() else None)
        return dict(status="analyzed", analysis_id=f"run.{len(calls)}", result={"n": len(calls)})

    monkeypatch.setattr(multiwfn_backend, "run", run)
    args = dict(operation="multiwfn", family="wavefunction", source_path=original.name,
                parameters=dict(kind="charges", method="hirshfeld-i"))
    assert not service.execute(args)["result"]["analysis_reused"]
    (radial / "O_0.rad").write_text(grid + "0.1\n")
    assert service.execute(args)["result"]["analysis_reused"]
    neutral.write_text(grid + "0.2\n")
    assert not service.execute(args)["result"]["analysis_reused"]
    neutral.unlink()
    assert not service.execute(args)["result"]["analysis_reused"]
    assert len(calls) == 3


@pytest.mark.parametrize(("cube_name", "sidecar_name"), [
    ("rdg.cub", "rdg.cub.domain.json"),
    ("rdg.cube", "rdg.cube.sciyue-domain.json"),
    ("c05e5af81503_func2.cub", "9edb3f4de4fd_func2.cub.domain.json"),
])
def test_external_cube_domain_is_not_lost_at_scalar_handoff(handoff, cube_name, sidecar_name):
    service, path, _ = handoff
    cube = path.parent / cube_name
    cube.write_text(RAW)
    digest = hashlib.sha256(cube.read_bytes()).hexdigest()
    side = path.parent / sidecar_name

    class Fields:
        def read_field(self, file, stream, **options):
            return {"format": "gaussian_cube", "source_sha256": hashlib.sha256(stream.read()).hexdigest()}

    service.field_registry = Fields()
    grid = {"operation": "field", "field_path": cube.name}
    for revision, kind in [("0" * 64, "full-grid"), (digest, "node-mask"), (digest, "unknown")]:
        side.write_text(json.dumps(dict(schema="sciyue-surface-domain/v1", sourceRevision=revision,
                                        validDomain={"kind": kind})))
        with pytest.raises(ValueError, match=r"cube_domain|restricted_cube"):
            service.execute(grid)
    side.write_text(json.dumps(dict(schema="sciyue-surface-domain/v1", sourceRevision=digest,
                                    validDomain={"kind": "full-grid"})))
    assert service.execute(grid)["result"]["source_sha256"] == digest
    cube.write_text(RAW.replace("single scalar", "restricted-domain"))
    with pytest.raises(ValueError, match="restricted_cube"):
        service.execute(dict(operation="multiwfn", family="grid", source_path=cube.name,
                             native_operation="analyze_basins", source_descriptor=dict(
                                 kind="grid-basin-cube", partitionFunction="electron-density", coordinateUnit="bohr")))
