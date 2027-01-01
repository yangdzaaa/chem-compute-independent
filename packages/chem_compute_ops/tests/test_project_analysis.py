from __future__ import annotations

import json
from pathlib import Path

import pytest
from chem_compute_core.molecular_analysis import result_document
from chem_compute_ops.project_analysis import ProjectAnalysisService
from chem_compute_ops.project_file_store import ProjectFileError, ProjectFileStore

pytest_plugins = ("packages.chem_compute_ops.tests.test_project_application",)


def test_single_frame_export_for_orca_and_contact_review(application):
    from ase.io import read

    app, _, root, evidence = application
    service = ProjectAnalysisService(ProjectFileStore(root, evidence, durable_store=app.durable_store))
    document = result_document({"atomnos": [1, 1],
        "atomcoords": [[[0, 0, 0], [0, 0, 3]], [[0, 0, 0], [0, 0, 2]]]},
        engine="orca", source={"segment_index": 0})
    request = {"operation": "export_data", "format": "xyz", "document": document,
               "output_path": "selected.xyz", "parameters": {"frame_index": 1}}
    service.execute(request)
    frames = read(root / "selected.xyz", index=":")
    assert len(frames) == 1 and frames[0].get_distance(0, 1) == 2
    analysis = service.execute({"operation":"trajectory", "document":document,
        "parameters":{"contact_groups":[[0],[1]], "contact_cutoff_angstrom":2.5}})["result"]
    assert analysis["frames"][0]["contacts"] == []
    assert analysis["frames"][1]["contacts"] == [{"atoms":[0,1], "distance_angstrom":2.0}]
    with pytest.raises(ValueError, match="frame_index"):
        service.execute({**request, "parameters":{"frame_index":-1}})


def test_shared_analysis_parser_reuse_edit_handoff_revisions_and_export(application):
    app, _, root, evidence = application
    files = ProjectFileStore(root, evidence, durable_store=app.durable_store)
    calls = []
    def reader(path, raw):
        calls.append(raw)
        return {"data": {"atomnos": [1, 1], "atomcoords": [[[0, 0, 0], [0, 0, 1]]],
            "etenergies": [20000], "etoscs": [.5]}, "source": {"segment_index": 0}}
    service = ProjectAnalysisService(files, readers={"gaussian": ("test.v1", reader)})
    (root / "output.log").write_text("first source")
    request = {"operation": "import", "engine": "gaussian", "source_path": "output.log"}
    first = service.execute(request)
    again = service.execute(request)
    assert len(calls) == 1 and again["parser_reused"]
    assert first["document"]["analysis_id"] == again["document"]["analysis_id"]
    (cache,) = list((evidence / "molecular-analysis").glob("*/*.json"))
    cache.write_text('{"truncated":')
    repaired = service.execute(request)
    assert repaired == first and len(calls) == 2
    saved = service.execute({"operation": "scene", "document": first["document"], "output_path": "view.scene.json"})
    loaded = service.execute({"operation": "load", "path": saved["path"]})
    human = loaded["document"]
    human["camera"]["azimuth"] = 90
    service.execute({"operation": "save", "path": saved["path"], "document": human, "base_sha256": loaded["sha256"]})
    assert service.execute({"operation": "load", "path": saved["path"]})["document"]["camera"]["azimuth"] == 90
    with pytest.raises(ProjectFileError):
        service.execute({"operation": "save", "path": saved["path"], "document": human, "base_sha256": loaded["sha256"]})
    assert len(service.execute({"operation": "revisions", "path": saved["path"]})["revisions"]) >= 2
    spectrum = service.execute({"operation": "uv_vis", "document": first["document"],
        "parameters": {"fwhm": .2}, "plot_path": "uv.plot.json"})
    assert spectrum["result"]["plot"]["figure_identity"]
    (root / "output.log").write_text("changed source")
    changed = service.execute(request)
    assert len(calls) == 3 and changed["document"]["analysis_id"] != first["document"]["analysis_id"]
    xlsx = service.execute({"operation": "export_data", "document": first["document"], "format": "xlsx", "output_path": "result.xlsx"})
    assert (root / xlsx["result"]["path"]).read_bytes().startswith(b"PK")


def test_native_backend_reports_windows_configuration_gap_without_execution(application, monkeypatch):
    app, _, root, evidence = application
    files = ProjectFileStore(root, evidence, durable_store=app.durable_store)
    service = ProjectAnalysisService(files)
    monkeypatch.delenv("CHEM_COMPUTE_MULTIWFN_EXECUTABLE", raising=False)
    (root / "sample.fchk").write_text("owned test wavefunction")
    result = service.execute({"operation": "multiwfn", "source_path": "sample.fchk", "family": "wavefunction", "parameters": {}})
    assert result["blockers"] == ["multiwfn_executable_not_configured"]


def test_analysis_document_numeric_identity_changes_for_units_and_source():
    data = {"scfenergies": [-10]}
    first = result_document(data, engine="orca", source={"sha256": "a" * 64})
    other = result_document(data, engine="orca", source={"sha256": "b" * 64})
    assert first["analysis_id"] != other["analysis_id"]
    assert json.loads(json.dumps(first))["units"]["scfenergies"] == "eV"


def test_native_analysis_reuses_content_and_backend_identity(application, monkeypatch):
    from chem_compute_core import multiwfn_backend

    app, _, root, evidence = application
    service = ProjectAnalysisService(ProjectFileStore(root, evidence, durable_store=app.durable_store))
    (root / "source.fchk").write_text("immutable source")
    backend = {"configured": True, "binary_sha256": "a", "settings_sha256": "b",
               "artifact_policy": "native-evidence.v5"}
    monkeypatch.setattr(multiwfn_backend, "backend_identity", lambda: backend)
    calls = []
    def run(request, **kwargs):
        calls.append(request)
        return {"status": "analyzed", "analysis_id": "analysis.mock", "result": {"value": 1}}
    monkeypatch.setattr(multiwfn_backend, "run", run)
    request = {"operation": "multiwfn", "source_path": "source.fchk", "family": "wavefunction", "parameters": {"method": "mulliken"}}
    first = service.execute(request)
    repeated = service.execute(request)
    assert len(calls) == 1 and repeated["analysis_reused"]
    assert first["status"] == repeated["status"] == "ok"
    assert repeated["result"] == {**first["result"], "analysis_reused": True}
    service.execute({**request, "output_path": "reused.json"})
    assert json.loads((root / "reused.json").read_text()) == repeated["result"]
    backend["binary_sha256"] = "changed"
    service.execute(request)
    assert len(calls) == 2
    backend["artifact_policy"] = multiwfn_backend.capabilities()["artifact_policy"]
    service.execute(request)
    assert len(calls) == 3
    assert service.execute(request)["analysis_reused"]
    assert len(calls) == 3


def test_native_companion_cache_binds_format_as_well_as_bytes(application, monkeypatch):
    from chem_compute_core import multiwfn_backend

    app, _, root, evidence = application
    service = ProjectAnalysisService(ProjectFileStore(root, evidence, durable_store=app.durable_store))
    (root / "source.fchk").write_text("wavefunction")
    for name in ("input.cube", "copy.cube", "input.xyz"):
        (root / name).write_text("same bytes")
    monkeypatch.setattr(multiwfn_backend, "backend_identity", lambda: {"configured": True})

    def run(request, **kwargs):
        path = Path(request["analysis_parameters"]["material"]["path"])
        return {"status": "analyzed", "analysis_id": "analysis.mock", "result": {"format": path.suffix}}

    monkeypatch.setattr(multiwfn_backend, "run", run)
    request = dict(operation="multiwfn", source_path="source.fchk", family="wavefunction")

    def call(path):
        return service.execute(dict(request, analysis_parameters={"material": {"project_path": path}}))["result"]

    assert call("input.cube")["result"]["format"] == ".cube"
    assert call("copy.cube")["analysis_reused"]
    changed = call("input.xyz")
    assert not changed["analysis_reused"] and changed["result"]["format"] == ".xyz"


def test_native_reference_content_invalidates_cache_in_fresh_service(application, monkeypatch):
    from chem_compute_core import multiwfn_backend

    app, _, root, evidence = application
    (root / "source.fchk").write_text("wavefunction")
    attachment = root / "reference.cube"
    attachment.write_text("first reference")
    monkeypatch.setattr(multiwfn_backend, "backend_identity", lambda: {"configured": True})

    def run(request, **kwargs):
        reference = request["analysis_parameters"]["reference"]
        return {
            "status": "analyzed",
            "analysis_id": "analysis.mock",
            "result": {"value": Path(reference["path"]).read_text()},
        }

    monkeypatch.setattr(multiwfn_backend, "run", run)
    write_bytes = Path.write_bytes
    staged = []

    def capture_staging(path, content):
        if path.parent.name.startswith("operation-"):
            staged.append((path.name, len(content)))
        return write_bytes(path, content)

    monkeypatch.setattr(Path, "write_bytes", capture_staging)
    request = {
        "operation": "multiwfn",
        "source_path": "source.fchk",
        "family": "surface",
        "native_operation": "distribution",
        "analysis_parameters": {"reference": {"project_path": "reference.cube"}},
    }

    def execute():
        files = ProjectFileStore(root, evidence, durable_store=app.durable_store)
        return ProjectAnalysisService(files).execute(request)

    assert execute()["result"]["result"]["value"] == "first reference"
    assert len(staged) == 2
    assert execute()["analysis_reused"]
    assert len(staged) == 2
    attachment.write_text("replacement")
    changed = execute()
    assert not changed["result"]["analysis_reused"]
    assert changed["result"]["result"]["value"] == "replacement"
    assert len(staged) == 4
    assert execute()["analysis_reused"]
    assert len(staged) == 4


@pytest.mark.parametrize("other, reused", [(b"same", True), (b"different", False)])
def test_concurrent_binary_export_requires_identical_content(application, monkeypatch, other, reused):
    app, _, root, evidence = application
    files = ProjectFileStore(root, evidence, durable_store=app.durable_store)
    service = ProjectAnalysisService(files)
    save = files.save

    def competing_save(path, model):
        (root / path).write_bytes(other)
        return save(path, model)

    monkeypatch.setattr(files, "save", competing_save)
    if reused:
        assert service._binary("field.cube", b"same")["reused"]
    else:
        with pytest.raises(ProjectFileError, match="file_revision_conflict"):
            service._binary("field.cube", b"same")
    assert (root / "field.cube").read_bytes() == other


def test_native_crosscheck_snapshots_source_once_and_keeps_compact_identity(application, monkeypatch):
    app, _, root, evidence = application
    files = ProjectFileStore(root, evidence, durable_store=app.durable_store)
    service = ProjectAnalysisService(files)
    path = root / "test.fchk"
    path.write_bytes(b"original wavefunction")
    observed = []

    def native(request, *, source_snapshot):
        observed.append(source_snapshot)
        path.write_bytes(b"replacement during batch")
        if request["family"] != "wavefunction":
            return {"status": "blocked", "blockers": ["unavailable in this fixture"]}
        return {"status": "ok", "result": {
            "analysis_id": "charges", "source_sha256": source_snapshot[1],
            "result": {"unit": "e", "atoms": [{"sourceIndex": 1, "element": "H", "value": 0.0}]},
        }}

    monkeypatch.setattr(service, "_wavefunction", native)
    request = {
        "operation": "multiwfn", "family": "crosscheck", "resources": {},
        "parameters": {"sources": [{
            "path": path.name, "charge": 0, "charge_tolerance": 1e-5, "norm_tolerance": 0.1,
            "charge_method": "mulliken", "orbital_ids": ["restricted:1"], "grid": {}, "quality": {},
        }]},
    }
    full = service.execute(request)["result"]
    assert len(observed) == 3
    assert all(same is observed[0] for same in observed)
    assert observed[0][0] == b"original wavefunction"
    assert "atoms" in full["rows"][0]["checks"][0]
    path.write_bytes(observed[0][0])
    compact = service.execute({**request, "parameters": {**request["parameters"], "detail": "compact"}})["result"]
    assert compact["analysis_id"] == full["analysis_id"]
    assert "atoms" not in compact["rows"][0]["checks"][0]
    assert len(observed) == 6
    source = request["parameters"]["sources"][0]
    source["sha256"] = "f" * 64
    revised = service.execute(request)["result"]["rows"][0]
    assert revised["status"] == "blocked"
    assert revised["reason"] == "native_wavefunction_revision_mismatch"
    assert len(observed) == 6


def test_native_cache_rebuild_keeps_conflicting_artifact_revisions(application, monkeypatch):
    from chem_compute_ops import project_analysis

    app, _, root, evidence = application
    files = ProjectFileStore(root, evidence, durable_store=app.durable_store)
    service = ProjectAnalysisService(files)
    (root / "native.fchk").write_bytes(b"wavefunction")
    invocations = []

    def run(request, *, workspace):
        workspace.mkdir()
        artifact = workspace / "report.txt"
        invocations.append(artifact)
        artifact.write_text(str(len(invocations)))
        return dict(
            status="ok", analysis_id="analysis.fixed", native_artifact_paths=[str(artifact)],
            source_sha256=request["source"]["sourceRevision"], result={"unit": "e", "atoms": []},
        )

    monkeypatch.setattr(project_analysis.multiwfn_backend, "run", run)
    monkeypatch.setattr(project_analysis.multiwfn_backend, "backend_identity", lambda: "test")
    request = dict(operation="multiwfn", family="wavefunction", source_path="native.fchk", resources={})
    first = service.execute(request)["result"]["artifacts"][0]
    cache, = (Path(evidence) / "molecular-native-results").rglob("*.json")
    cache.write_text("{broken")
    second = service.execute(request)["result"]["artifacts"][0]
    assert second["path"] != first["path"] and second["sha256"] != first["sha256"]
    assert (root / first["path"]).read_bytes() == b"1"
    assert (root / second["path"]).read_bytes() == b"2"
    replay = service.execute(request)
    assert replay["analysis_reused"] and replay["result"]["artifacts"] == [second]
    assert len(invocations) == 2


def test_native_charge_comparison_requires_mapped_source_revisions(application, monkeypatch):
    import hashlib

    from ase.units import Bohr

    app, _, root, evidence = application
    service = ProjectAnalysisService(
        ProjectFileStore(root, evidence, durable_store=app.durable_store)
    )
    (root / "left.fchk").write_bytes(b"left")
    (root / "right.fchk").write_bytes(b"right")
    wrong_order = root / "wrong-order.fchk"
    wrong_order.write_bytes(b"wrong")

    def native(request, *, source_snapshot):
        if request["operation"] == "wavefunction":
            left = source_snapshot[0] != b"right"
            atoms = [{"atomicNumber": 8, "positionBohr": [0, 0, 0]},
                     {"atomicNumber": 1, "positionBohr": [2 if left else 3, 0, 0]}]
            return {"status": "ok", "result": dict(
                sourceSha256=source_snapshot[1], charge=0,
                atoms=atoms if left else atoms[::-1],
                orbitals=[dict(spin="alpha", occupation=5), dict(spin="beta", occupation=4)],
            )}
        if request["family"] != "wavefunction":
            return {"status": "blocked"}
        values = (
            (("O", -1.0), ("H", 1.0))
            if source_snapshot[0] == b"left"
            else (("H", 0.75), ("O", -0.75))
        )
        return {
            "status": "ok",
            "result": {
                "analysis_id": source_snapshot[1],
                "source_sha256": source_snapshot[1],
                "result": {
                    "unit": "e",
                    "atoms": [
                        {"sourceIndex": i, "element": element, "value": value}
                        for i, (element, value) in enumerate(values, 1)
                    ],
                },
            },
        }

    monkeypatch.setattr(service, "_wavefunction", native)
    common = dict(
        charge=0,
        charge_tolerance=1e-6,
        norm_tolerance=0.1,
        charge_method="mulliken",
        orbital_ids=["restricted:1"],
        grid={},
        quality={},
        represented_electron_count=9,
        alpha_minus_beta=1,
    )
    pair = dict(left=0, right=1, right_atom_map=[1, 0])
    raw = f"2\nordered dependency\nH {2 * Bohr} 0 0\nO 0 0 0\n".encode()
    (root / "geometry.xyz").write_bytes(raw)
    binding = dict(path="geometry.xyz", sha256=hashlib.sha256(raw).hexdigest(),
                   max_rmsd_angstrom=1e-5, atom_map=[1, 0])
    result = service.execute(
        {
            "operation": "multiwfn",
            "family": "crosscheck",
            "resources": {},
            "parameters": {
                "detail": "compact",
                "sources": [dict(common, path="left.fchk", geometry=binding), dict(common, path="right.fchk"),
                            dict(common, path="left.fchk", represented_electron_count=10),
                            dict(common, path="left.fchk", geometry={**binding, "sha256": "f" * 64}),
                            dict(common, path="left.fchk", geometry={**binding, "atom_map": [0, 1]}),
                            dict(common, path=wrong_order.name)],
                "charge_comparisons": [
                    dict(pair, max_geometry_rmsd_angstrom=0.3),
                    dict(pair, right_atom_map=[0, 1]),
                    dict(pair, right_atom_map=[1, 1]),
                    dict(pair, max_geometry_rmsd_angstrom=0.01),
                ],
            },
        }
    )["result"]
    good, wrong, duplicate, geometry = result["charge_comparisons"]
    assert good["status"] == "compared" and good["delta_e"] == 0
    assert good["atoms"][0]["delta_e"] == 0.25
    assert wrong["reason"] == "mapped_charge_elements_differ"
    assert duplicate["reason"] == "charge_atom_map_not_bijective"
    assert 0.26 < good["geometry_rmsd_angstrom"] < 0.27
    assert geometry["reason"] == "mapped_charge_geometry_mismatch"
    assert result["rows"][0]["wavefunction_state"]["alpha_minus_beta"] == 1
    assert result["rows"][2]["reason"] == "represented_wavefunction_electron_count_mismatch"
    assert result["rows"][0]["geometry"]["rmsd_angstrom"] < 1e-10
    assert result["rows"][3]["reason"] == "native_geometry_revision_mismatch"
    assert result["rows"][4]["reason"] == "native_geometry_atom_order_mismatch"
    assert result["rows"][5]["checks"][0]["reason"] == "charge_elements_do_not_match_wavefunction"


def test_native_wavefunction_rejects_an_outdated_source_digest(application):
    app, _, root, evidence = application
    service = ProjectAnalysisService(ProjectFileStore(root, evidence, durable_store=app.durable_store))
    (root / "source.fchk").write_bytes(b"replaced same-name source")
    with pytest.raises(ValueError, match="native_wavefunction_revision_mismatch"):
        service.execute({
            "operation": "multiwfn", "family": "reactivity", "source_path": "source.fchk",
            "source_descriptor": {"sourceRevision": "c" * 64},
        })


def test_native_crosscheck_isolates_same_name_revision_change(application, monkeypatch):
    app, _, root, evidence = application
    service = ProjectAnalysisService(
        ProjectFileStore(root, evidence, durable_store=app.durable_store)
    )
    source = root / "source.fchk"
    source.write_bytes(b"first wavefunction")

    def native(request, *, source_snapshot):
        assert source_snapshot[0] == b"first wavefunction"
        source.write_bytes(b"other wavefunction")
        return {"status": "blocked", "blockers": ["fixture"]}

    monkeypatch.setattr(service, "_wavefunction", native)
    spec = dict(path=source.name, charge=0, charge_tolerance=1e-5, norm_tolerance=0.1,
                charge_method="mulliken", orbital_ids=["restricted:1"], grid={}, quality={})
    first, second = service.execute(dict(
        operation="multiwfn", family="crosscheck", resources={}, parameters={"sources": [spec, spec]},
    ))["result"]["rows"]
    assert first["status"] == "incomplete"
    assert second["reason"] == "native_wavefunction_changed_during_batch"


def test_reimport_streams_large_hits_and_revalidates_evicted_source(application, monkeypatch):
    from contextlib import contextmanager

    app, _, root, evidence = application
    files = ProjectFileStore(root, evidence, durable_store=app.durable_store)
    path = root / "output.log"
    path.write_bytes(b"A" * (1 << 20))
    sizes = []
    open_binary = files.open_binary

    @contextmanager
    def monitored(name):
        with open_binary(name) as stream:
            read = stream.read

            def record(size=-1):
                sizes.append(size)
                return read(size)

            stream.read = record
            yield stream

    def reader(name, raw):
        return {"data": {"first": raw[0]}, "source": {"segment_index": 0}}

    monkeypatch.setattr(files, "open_binary", monitored)
    service = ProjectAnalysisService(files, readers={"orca": ("test.v1", reader)})
    request = dict(operation="import", engine="orca", source_path=path.name)
    try:
        first = service.execute(request)
        sizes.clear()
        again = service.execute(request)
        assert again["parser_reused"] and again["document"] == first["document"]
        assert len(sizes) > 1 and 0 < min(sizes) <= max(sizes) < path.stat().st_size
        (entry,) = (evidence / "molecular-analysis").glob("*/*.json")
        entry.write_bytes(b"{")
        assert service.execute(request) == first
        entry.write_bytes(b"{")
        get_source = service._source

        def replaced(name):
            path.write_bytes(b"B" * (1 << 20))
            return get_source(name)

        monkeypatch.setattr(service, "_source", replaced)
        with pytest.raises(ValueError, match="source_changed_during_analysis_read"):
            service.execute(request)
        assert service.execute(request)["document"]["data"]["first"] == ord("B")
    finally:
        path.unlink()


def test_candidate_export_shares_one_log_snapshot_between_import_and_state_check(application, monkeypatch):
    from contextlib import contextmanager

    from chem_compute_campaign.project_analysis import build_analysis_readers

    app, _, root, evidence = application
    path = root / "trial.out"
    path.write_text(
        "! HF def2-SVP Opt\nTotal Charge Charge .... 0\nMultiplicity Mult .... 2\n"
        "CARTESIAN COORDINATES (ANGSTROEM)\n------------------\n O 0 0 0\n H 0.97 0 0\n\n"
        " *** SCF CONVERGED AFTER 5 CYCLES ***\n Expectation value of <S**2> : 0.7500\n"
        "THE OPTIMIZATION HAS CONVERGED\nFINAL ENERGY EVALUATION AT THE STATIONARY POINT\n"
        "FINAL SINGLE POINT ENERGY -75.0\nOPTIMIZATION RUN DONE\n****ORCA TERMINATED NORMALLY****\n"
    )
    files = ProjectFileStore(root, evidence, durable_store=app.durable_store)
    service = ProjectAnalysisService(files, readers=build_analysis_readers())
    archived = service.execute(dict(operation="import", engine="orca", source_path=path.name))
    (cache,) = (evidence / "molecular-analysis").glob("*/*.json")
    cache.write_bytes(b"{")
    opened = []
    original = files.open_binary

    @contextmanager
    def count(name):
        opened.append(name)
        with original(name) as stream:
            yield stream

    monkeypatch.setattr(files, "open_binary", count)
    args = dict(operation="export_data", format="xyz", output_path="candidate.extxyz", document=archived["document"],
                parameters=dict(frame_index=0, optimization_candidate=dict(smiles="[OH]", rmsd_angstrom=0.001)))
    result = service.execute(args)["result"]
    assert opened.count(path.name) == 1
    assert result["frame_origins"][0]["multiplicity"] == 2
    path.write_text(path.read_text().replace("0.97", "0.98"))
    with pytest.raises(ValueError, match="optimization_source_revision_mismatch"):
        service.execute(dict(args, output_path="stale.extxyz"))
    assert not (root / "stale.extxyz").exists()
