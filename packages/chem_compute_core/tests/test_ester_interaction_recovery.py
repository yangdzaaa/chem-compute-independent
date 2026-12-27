"""Session-local recovery must not reconnect mismatched interaction data."""

import threading

import pytest
from chem_compute_core._ester import analysis_result_wire as wire
from chem_compute_core._ester import interaction_analysis as interaction
from test_ester_grid_surface import RAW


@pytest.fixture
def completed(tmp_path):
    session = object.__new__(interaction.InteractionAnalysisSession)
    session.closed = False
    session.cancelled = threading.Event()
    session.source_stat = None
    session.context = {"sourceRevision": "a" * 64}
    session.resources = {"memoryBudgetBytes": 4096}
    session.fields = {}
    stamp = dict(session.context, analysisId="rdg", requestId="restore")
    for key in ("signed", "rdg"):
        path = tmp_path / (key + ".cub")
        path.write_text(RAW)
        revision = wire.sha256_file(path)
        sidecar = tmp_path / (key + ".cub.domain.json")
        wire.write_domain_record(sidecar, dict(
            schema="sciyue-surface-domain/v1", sourceRevision=revision, context=session.context,
            validDomain={"kind": "full-grid"},
        ))
        session.fields[key] = dict(
            path=str(path), revision=revision, metadataPath=str(sidecar),
            metadataRevision=wire.sha256_file(sidecar), metadataBytes=sidecar.stat().st_size,
            analysisId="rdg", descriptor=dict(id=key, grid=dict(dimensions=[2, 2, 2])),
        )
    log = tmp_path / "native-output.txt"
    log.write_text("source\n")
    session.generations = {
        "g": dict(
            analysisId="rdg", mappingId="signed", fieldIds={"rdg": "rdg"}, method="rdg",
            fragments=[], quality={}, integrals=[],
            provenance={"rawArtifacts": [{"name": log.name, "revision": wire.sha256_file(log)}]},
        )
    }
    return session, dict(stamp=stamp, generationId="g")


def test_interaction_recovery_checks_whole_allocation_and_raw_evidence(completed, tmp_path):
    session, request = completed
    assert session.restore_fields(request)["fields"]["rdg"]["id"] == "rdg"
    session.resources["memoryBudgetBytes"] = 100  # each field fits, both together do not
    with pytest.raises(interaction.InteractionError, match="memory"):
        session.restore_fields(request)
    session.resources["memoryBudgetBytes"] = 4096
    log = tmp_path / "native-output.txt"
    log.write_text("altered\n")
    with pytest.raises(interaction.InteractionError, match="artifact"):
        session.restore_fields(request)
    log.write_text("source\n")
    assert session.restore_fields(request)["mapping"]["id"] == "signed"
    with pytest.raises(interaction.InteractionError):
        session.restore_fields(dict(request, stamp=dict(request["stamp"], analysisId="other")))


@pytest.mark.parametrize("name", ["rdg.cub", "rdg.cub.domain.json"])
def test_interaction_missing_and_aliased_artifact_recovery(tmp_path, completed, name):
    session, request = completed
    target = tmp_path / name
    archived = target.rename(tmp_path / "archived")
    export = dict(stamp=request["stamp"], fieldId="rdg")
    for operation, args in [(session.export_cube, export), (session.restore_fields, request)]:
        with pytest.raises(interaction.InteractionError):
            operation(args)
    archived.rename(target)
    assert session.export_cube(export)["name"] == "rdg.cub"
    assert session.restore_fields(request)["method"] == "rdg"
    archived = target.rename(tmp_path / "archived")
    try:
        target.symlink_to(archived)
    except OSError:
        pytest.skip("creating links unavailable")
    with pytest.raises(interaction.InteractionError):
        session.export_cube(export)
    with pytest.raises(interaction.InteractionError):
        session.restore_fields(request)
