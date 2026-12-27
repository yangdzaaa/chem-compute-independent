"""Local snapshot, explicit input and ordered coordinate provenance must agree."""

import json
from hashlib import sha256
from pathlib import Path

import pytest
from _mcp_test_helpers import import_structure_server

_SI = "Si\n1\n0 2.7 2.7\n2.7 0 2.7\n2.7 2.7 0\nSi\n2\nDirect\n0 0 0\n.25 .25 .25\n"


def _options(root, raw=_SI, fmt="poscar"):
    return dict(
        provider_id="provider.cod",
        record_id="local-crystal",
        write_source_artifact=True,
        source_artifact_dir=str(root),
        fixture=dict(content=raw, content_format=fmt),
    )


def _package(server, record, **kw):
    return server.structure_prepare_canonical_package(
        dict(source_record=record, task_family="bulk", **kw)
    )["structure_package"]


@pytest.mark.parametrize(
    "change",
    [
        "explicit",
        "record_id",
        "provider_id",
        "content_format",
        "source_artifact_ref",
        "sidecar",
        "missing_sidecar",
        "omitted_sidecar",
        "unsupported_provider_claim",
        "basis",
    ],
)
def test_canonical_handoff_rejects_relabelled_source(tmp_path, change):
    server = import_structure_server()
    record = server.structure_resolve_source_record(_options(tmp_path))["source_record"]
    path = Path(record["source_artifact_snapshot_path"])
    sidecar = Path(record["source_provenance_path"])
    kwargs = {}
    if change == "explicit":
        alternate = tmp_path / "POSCAR"
        alternate.write_text(_SI.replace("Si", "Cu"))
        kwargs["structure_path"] = str(alternate)
    elif change == "sidecar":
        payload = json.loads(sidecar.read_bytes())
        payload["content_hash"] = "sha256:" + "9" * 64
        sidecar.write_text(json.dumps(payload))
    elif change == "missing_sidecar":
        sidecar.unlink()
    elif change == "omitted_sidecar":
        record.pop("source_provenance_path")
        record["record_id"] = "other"
    elif change == "unsupported_provider_claim":
        record = {"provider_id": "provider.cod", "record_id": "other"}
        kwargs["structure_path"] = str(path)
    elif change == "basis":
        kwargs["coordinate_basis"] = "Cartesian"
    else:
        record[change] = "other"
    with pytest.raises(ValueError, match=r"source_artifact_|coordinate_basis_mismatch"):
        _package(server, record, **kwargs)
    assert path.read_bytes() == _SI.encode()


def test_same_bytes_and_untyped_metadata_remain_separate(tmp_path):
    server = import_structure_server()
    copy = tmp_path / "POSCAR"
    copy.write_text(_SI)
    record = server.structure_resolve_source_record(_options(tmp_path))["source_record"]
    same = _package(server, record, structure_path=str(copy), coordinate_basis="fractional")
    assert same["source_artifact_ref"] == record["source_artifact_ref"]
    assert same["canonical_object"]["coordinate_basis"] == "direct"
    metadata = server.structure_resolve_source_record(_options(tmp_path, "local notes", None))[
        "source_record"
    ]
    local = _package(server, metadata, structure_path=str(copy))
    assert local["source_artifact_ref"] != metadata["source_artifact_ref"]
    assert local["source_artifact"]["provider_id"] is None
    assert local["source_artifact"]["snapshot_path"] == str(copy)
    assert (
        local["conversion_receipt"]["input_content_hash"]
        == "sha256:" + sha256(copy.read_bytes()).hexdigest()
    )
    assert "unbound_metadata_local_input" in local["conversion_receipt"]["warnings"]


def test_conflicting_basis_does_not_leave_a_canonical_cif_conversion(tmp_path):
    from ase.build import bulk
    from ase.io import write

    path = tmp_path / "bulk.cif"
    write(path, bulk("Si", "diamond", a=5.43))
    server = import_structure_server()
    with pytest.raises(ValueError, match="coordinate_basis_mismatch"):
        _package(server, {}, structure_path=str(path), coordinate_basis="Cartesian")
    assert not path.with_suffix(".canonical.vasp").exists()
    retry = _package(server, {}, structure_path=str(path), coordinate_basis="Direct")
    assert retry["canonical_object"]["coordinate_basis"] == "direct"
    assert "reused_existing_canonical_poscar_handoff" not in retry["conversion_receipt"]["warnings"]


def test_interrupted_snapshot_publishing_retries_without_truncated_sidecar(tmp_path, monkeypatch):
    server = import_structure_server()
    import chem_compute_core.file_output as output

    original = output.os.fsync
    count = 0

    def fail_second(fd):
        nonlocal count
        count += 1
        if count == 2:
            raise OSError("interrupted provenance write")
        original(fd)

    with monkeypatch.context() as isolated:
        isolated.setattr(output.os, "fsync", fail_second)
        with pytest.raises(OSError, match="interrupted provenance write"):
            server.structure_resolve_source_record(_options(tmp_path))
    assert [p.read_bytes() for p in tmp_path.iterdir()] == [_SI.encode()]
    record = server.structure_resolve_source_record(_options(tmp_path))["source_record"]
    package = _package(server, record)
    assert package["canonical_object"]["elements"] == ["Si"]
    assert len(list(tmp_path.iterdir())) == 2
