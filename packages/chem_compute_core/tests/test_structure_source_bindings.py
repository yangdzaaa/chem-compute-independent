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


def test_cif_candidate_sites_survive_canonical_and_vasp_handoffs(tmp_path):
    import numpy as np
    from ase.io import read
    from chem_compute_core.project_cif_io import CIF_ORDER_BLOCKER, read_cif_structure
    from chem_compute_core.project_scientific import structure_dto
    from chem_compute_core.project_structure_candidates import (
        geometry_from_source,
        serialize_structure_candidate,
    )
    from test_vasp_defect_handoff import call

    dto = structure_dto(
        engine="vasp", path="input.extxyz", content=b"local model", format="extxyz",
        symbols=["O", "Cu", "O"], positions=[[1, 1, 1], [3, 3, 3], [4, 1, 1]],
        cell=[[6, 0, 0], [1, 6, 0], [0, 0, 6]], pbc=[True] * 3,
    )
    data = serialize_structure_candidate(
        dto, geometry_from_source(dto), "cif", require_ack=False
    )["content"]
    cif = tmp_path / "ordered.cif"
    cif.write_bytes(data)
    model = read_cif_structure("vasp", cif.name, data)
    package = call("structure_prepare_canonical_package", source_record={},
                   structure_path=str(cif), task_family="bulk")["structure_package"]
    native = Path(package["canonical_object"]["canonical_structure_path"])
    assert package["canonical_object"]["elements"] == dto["symbols"]
    assert native.read_text().splitlines()[5].split() == dto["symbols"]
    atoms = read(native, format="vasp")
    assert atoms.get_chemical_symbols() == model["symbols"] == dto["symbols"]
    np.testing.assert_allclose(atoms.positions, model["positions"], atol=1e-8)
    plan = call("vasp_recommend_task_settings", workdir=str(tmp_path), structure_path=str(native),
                task_family="relax", periodic_boundary_flags=[True] * 3)
    args = plan["application_plan"]["preview_parameters"]
    dest = tmp_path / "relax"
    args.update(workdir=str(dest), project_root=str(tmp_path))
    preview = call("vasp_input_bundle_compile", **args)
    assert preview["status"] == "preview" and not dest.exists()
    digest = sha256(native.read_bytes()).hexdigest()
    assert preview["structure_identity"]["planned_sha256"] == digest
    assert package["conversion_receipt"]["output_content_hash"] == "sha256:" + digest
    reasons = {k: f"合成晶体检查 {k} 的预览设置" for k in preview["missing_incar_parameter_reasons"]}
    args.update(write=True, parameter_reasons=reasons)
    saved = call("vasp_input_bundle_compile", **args)
    assert saved["status"] == "partial" and saved["deferred_inputs"] == ["POTCAR"]
    assert (dest / "POSCAR").read_bytes() == native.read_bytes()
    assert cif.read_bytes() == data

    # Unrecoverable labels do not authorize inventing a permutation.
    other = tmp_path / "missing.cif"
    other.write_bytes(data.replace(b"ccsite2", b"O3"))
    server = import_structure_server()
    receipt = _package(server, {}, structure_path=str(other))["conversion_receipt"]
    assert "cif_ccsite_labels_incomplete_or_duplicated_parser_order_used" in receipt["warnings"]
    partial = tmp_path / "partial.cif"
    lines = data.decode().splitlines()
    partial.write_text("\n".join(
        line.rsplit(None, 1)[0] + " 0.5" if "ccsite1" in line else line for line in lines
    ) + "\n")
    with pytest.raises(ValueError, match=CIF_ORDER_BLOCKER):
        _package(server, {}, structure_path=str(partial))
    assert not partial.with_suffix(".canonical.vasp").exists()
