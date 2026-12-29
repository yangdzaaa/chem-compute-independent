"""Check persisted interface provenance after file IDs change on export."""

import hashlib

import pytest
from chem_compute_core.project_structure_candidates import geometry_from_source
from packages.chem_compute_ops.tests import test_structure_workbench_operations

file_store = test_structure_workbench_operations.files


@pytest.mark.parametrize("edited", [False, True])
@pytest.mark.parametrize(
    "target,destination",
    [("extxyz", "complex.extxyz"), ("vasp", "POSCAR.adsorbed"), ("xyz", "complex.xyz")],
)
def test_saved_interface_binding_uses_exported_identity(file_store, edited, target, destination):
    files = file_store
    source_path = "tube.extxyz"
    raw = (
        b'4\nLattice="10 0 0 0 12 0 0 0 15" pbc="T F F" '
        b"Properties=species:S:1:pos:R:3:atom_id:I:1\n"
        b"C 9.5 6 4 31\nC .5 6 4 32\nC 9.5 6 5 33\nN 9.5 5 4 34\n"
    )
    (files.root / source_path).write_bytes(raw)
    (files.root / "ligand.xyz").write_text("2\nCN\nC 0 0 0\nN 0 0 1.2\n")
    source = files.get_structure(source_path)
    ids = source["site_ids"]
    ligand = geometry_from_source(files.get_structure("ligand.xyz"))
    ligand["site_properties"] = {"atom_id": [41, 42]}
    step = dict(
        operation="adsorbate",
        parameters=dict(
            height_reference="local_site",
            height=2.0,
            molecule_index=0,
            binding_site_ids=ids[:2],
            frame_site_ids=ids[:3],
            outward_hint=[0, 1, 0],
            molecule_axis=[0, 0, 1],
            molecule_tangent=[1, 0, 0],
            direction="surface_normal",
            adsorbate_geometry=ligand,
        ),
    )
    base = source["source_sha256"]
    candidate = files.preview_structure(source_path, dict(base_sha256=base, **step))
    geometry = candidate["geometry"]
    if edited:
        geometry["positions"][4][1] -= 1.9
        geometry["positions"][4][0] -= 0.5
    req = dict(
        geometry=geometry,
        base_sha256=base,
        target_format=target,
        save_as=destination,
        candidate=dict(steps=[step], final_edit=edited),
    )
    conversion = files.preview_conversion(source_path, req)
    assert not (files.root / destination).exists()
    if target != "extxyz":
        from chem_compute_ops.project_file_store import ProjectFileError

        assert "site_properties_not_representable_in_target" in conversion["conversion_losses"]
        with pytest.raises(ProjectFileError, match="loss_acknowledgement"):
            files.save_structure(source_path, req)
        req["acknowledged_losses"] = conversion["conversion_losses"]
    saved = files.save_structure(source_path, req)
    assert (files.root / source_path).read_bytes() == raw
    export = saved["scientific_lineage"]["interface_export"]
    assert export == conversion["lineage"]["interface_export"]
    reopened = files.get_structure(destination)
    assert (
        export["output_sha256"]
        == hashlib.sha256((files.root / destination).read_bytes()).hexdigest()
    )
    # The ligand carbon precedes the substrate nitrogen after POSCAR grouping.
    order = [0, 1, 2, 4, 3, 5] if target == "vasp" else list(range(6))
    assert reopened["symbols"] == [geometry["symbols"][i] for i in order]
    for row, original in enumerate(order):
        assert reopened["positions"][row] == pytest.approx(geometry["positions"][original], abs=1e-6)
    assert export["binding_site_id"] == reopened["site_ids"][order.index(4)]
    assert export["substrate_site_ids"] == reopened["site_ids"][:2]
    if target == "extxyz":
        assert reopened["metadata"]["site_properties"]["atom_id"] == [31, 32, 33, 34, 41, 42]
        assert reopened["pbc"] == [True, False, False]
    else:
        assert reopened["pbc"] == [target == "vasp"] * 3
    assert export["placement_replayed_without_edits"] is not edited
    assert ("interface_pose_requires_recheck_after_edit" in saved["scientific_warnings"]) is edited
    revision = files.list_revisions(destination)[-1]
    assert revision["metadata"]["scientific_lineage"]["interface_export"] == export
