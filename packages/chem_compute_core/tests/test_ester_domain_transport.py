"""Exact transfer and restore of completed, source-bound scalar fields."""

import base64
import json
import os
import threading

import numpy as np
import pytest
from chem_compute_core._ester import analysis_result_wire as wire
from chem_compute_core._ester import surface_analysis as surface
from test_ester_grid_surface import RAW


@pytest.mark.parametrize("bad", [256, -256, 1.25, float("nan")])
def test_no_lossy_mask_conversion(bad):
    with pytest.raises(ValueError):
        wire.packed_mask(np.array([0, 1, bad]))


def test_domain_pages_and_legacy_spacing(tmp_path):
    path = tmp_path / "esp.cub.domain.json"
    nodes = (np.arange(100001) % 2).astype("uint8")
    for length in (0, 65495, 65500, 65535):
        data = dict(note="a" * length, validDomain=dict(kind="node-mask", maskBinary=wire.packed_mask(nodes)))
        wire.write_domain_record(path, data)
        digest = wire.sha256_file(path)
        loaded = wire.read_domain_record(path, digest, nodes.size)
        np.testing.assert_array_equal(surface.domain_node_mask(loaded["validDomain"], nodes.size), nodes)
        assert loaded["note"] == data["note"]
        path.write_text(json.dumps(json.loads(path.read_bytes())))
        with pytest.raises(ValueError):
            wire.read_domain_record(path, digest, nodes.size)
        digest = wire.sha256_file(path)
        loaded = wire.read_domain_record(path, digest, nodes.size)
        np.testing.assert_array_equal(surface.domain_node_mask(loaded["validDomain"], nodes.size), nodes)
        for size in (nodes.size - 1, nodes.size + 1):
            with pytest.raises(ValueError):
                wire.read_domain_record(path, digest, size)


@pytest.mark.parametrize("body", [
    '"maskBase64":"AAE=","maskBase64":""',
    '"maskBase64":"AAE=","maskBinary":[1,0]',
    '"maskBase64":"AAE=","mask":[1,0]',
    '"maskBase64":"AAI="',
    '"maskBase64":"AAE"',
    '"maskBase64":"AAE=","count":NaN',
])
def test_ambiguous_or_broken_sidecar(tmp_path, body):
    path = tmp_path / "mask.json"
    path.write_text('{"validDomain":{"kind":"node-mask",' + body + '}}')
    with pytest.raises(ValueError):
        wire.read_domain_record(path, wire.sha256_file(path), 2)


def test_segmented_results_are_exact_and_owned(tmp_path):
    source = tmp_path / "original.cub"
    source.write_text(RAW)
    digest = wire.sha256_file(source)
    array = np.arange(30).reshape((5, 6))[:, ::2]
    text = "水" * 65537
    rows = list(range(4097))
    doc = wire.managed_result(dict(
        raw=wire.cube_export_file("density", source, digest, (source, digest)),
        rows=wire.ExportRows(["row 1", "row 2"]), text=text, large=rows,
        array=wire.packed_values(array), small=[1, 2],
        dataBase64=base64.b64encode(b"x" * 230000).decode()), tmp_path)

    def read(record):
        data = (tmp_path / record["esResultAttachment"]).read_bytes()
        assert len(data) == record["bytes"]
        return data

    assert read(doc["raw"]["file"]) == read(doc["raw"]["domain"]["file"]) == source.read_bytes()
    assert read(doc["rows"]) == b"row 1\nrow 2\n"
    assert read(doc["text"]).decode() == text
    assert [json.loads(line) for line in read(doc["large"]).splitlines()] == rows
    assert read(doc["array"]) == array.astype("<f8").tobytes()
    assert read(doc["dataBase64"]) == b"x" * 230000
    assert doc["small"] == [1, 2]
    with pytest.raises(FileExistsError):
        wire.ExportRows(["other"]).copy_verified(source)
    assert wire.sha256_file(source) == digest


@pytest.mark.parametrize("failure", ["truncated", "wrong-digest", "after-padding", "jsonl"])
def test_failed_encoding_never_reclaims_someone_elses_file(tmp_path, failure):
    source = tmp_path / "es-result-existing.bin"
    source.write_bytes(b"user")
    data = dict(first=wire.packed_mask(np.array([1, 0])))
    if failure == "truncated":
        data["maskBase64"] = "AAE"
    elif failure == "after-padding":
        data["maskBase64"] = "AAAA" * 65535 + "AA==" + "AQ=="
    elif failure == "jsonl":
        data["items"] = [1] * 4096 + [float("nan")]
    else:
        data["file"] = wire.ExportFile(source, "0" * 64)
    with pytest.raises(ValueError):
        wire.managed_result(data, tmp_path)
    assert list(tmp_path.iterdir()) == [source]
    assert source.read_bytes() == b"user"


def _session():
    session = surface.SurfaceAnalysisSession.__new__(surface.SurfaceAnalysisSession)
    session.context = dict(sourceRevision="1" * 64)
    session.resources = dict(memoryBudgetBytes=4096)
    session.source_stats = []
    session.closed = False
    session.cancelled = threading.Event()
    session.fields = {}
    session.generations = {}
    return session, dict(sourceRevision="1" * 64, analysisId="a", requestId="r")


def test_import_export_rechecks_bytes_not_just_size_and_mtime(tmp_path):
    session, stamp = _session()
    path = tmp_path / "reference.cub"
    path.write_text(RAW)
    session.shape = surface.read_scalar_cube(path)
    metadata = dict(id="rho", source={"revision": session.shape["revision"]}, validDomain={"kind": "full-grid"})
    session.source = dict(kind="cube-pair", shape=dict(path=str(path), fieldMetadata=metadata))
    info = path.stat()
    session.source_stats.append((path, info.st_size, info.st_mtime_ns))
    request = dict(stamp=stamp, fieldId="rho")
    assert session.export_cube(request)["text"] == RAW
    path.write_text(RAW.replace("6.0 7.0", "6.0 8.0"))
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
    with pytest.raises(surface.SurfaceError, match="changed"):
        session.export_cube(request)


def test_restored_mask_must_belong_to_field_context_and_isovalue(tmp_path):
    session, stamp = _session()
    for name in ("rho", "esp"):
        path = tmp_path / (name + ".cub")
        path.write_text(RAW.replace("single scalar", name))
        revision = wire.sha256_file(path)
        session.fields[name] = dict(
            path=str(path), revision=revision, restricted=name == "esp", stamp=stamp,
            descriptor=dict(id=name, source=dict(revision=revision), validDomain=dict(kind="full-grid")))
    session.generations["r"] = dict(analysisId="a", shapeId="rho", mappingId="esp", isovalue=.001,
                                    quality={}, provenance=dict(rawArtifacts=[]))
    request = dict(stamp=stamp, generationId="r")
    item = session.fields["esp"]
    sidecar = tmp_path / "esp.cub.domain.json"
    bound = dict(shapeSourceRevision=session.fields["rho"]["revision"], shapeFieldId="rho", isovalue=.001)
    domain = dict(kind="node-mask", restrictedTo=bound, maskBinary=wire.packed_mask(np.ones(8, dtype="uint8")))
    meta = dict(schema="sciyue-surface-domain/v1", sourceRevision=item["revision"],
                context=session.context, validDomain=domain)

    def save(data):
        wire.write_domain_record(sidecar, data)
        item["domainRevision"] = wire.sha256_file(sidecar)

    save(meta)
    restored = session.restore_fields(request)
    assert restored["pair"]["mapping"]["valuesBinary"].array.tolist() == list(range(8))
    exported = session.export_cube(dict(stamp=stamp, fieldId="esp"))
    assert exported["domain"]["file"].revision == item["domainRevision"]
    for changed in [dict(meta, sourceRevision="f" * 64), dict(meta, context={}),
                    dict(meta, validDomain=dict(kind="full-grid")),
                    *(dict(meta, validDomain=dict(domain, restrictedTo=dict(bound, **updates)))
                      for updates in ({"shapeFieldId": "other"}, {"isovalue": .002}))]:
        save(changed)
        with pytest.raises(surface.SurfaceError):
            session.restore_fields(request)
    save(meta)
    sidecar.write_bytes(b"")
    with pytest.raises(surface.SurfaceError):
        session.export_cube(dict(stamp=stamp, fieldId="esp"))
    with pytest.raises(surface.SurfaceError):
        session.restore_fields(request)
    save(meta)
    assert session.restore_fields(request)["pair"]["isovalue"] == .001
