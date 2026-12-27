"""Failure boundaries shared by the manual and operator-backed render paths."""

from __future__ import annotations

import sys
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest
from chem_compute_vasp.production_structure_review import (
    VaspDualRenderBackend,
    VaspDualRenderBackendError,
)
from chem_compute_vasp.structure_review_coverage import (
    projected_occlusions,
    validate_projected_render_coverage,
    visible_atom_styles,
)
from chem_compute_vasp.structure_review_profiles import (
    OVITO_RENDER_PROFILE,
    PYVISTA_RENDER_PROFILE,
    RenderIntegrityError,
    species_style,
)
from chem_compute_vasp.structure_review_rules import (
    SemanticComparisonError,
    StructureSemanticRecord,
    parse_ase_vasp_semantic,
    parse_pymatgen_vasp_semantic,
)
from chem_compute_vasp.structure_review_vasp_input import validate_vasp_selective_flags
from PIL import Image

from chem_compute_core import RenderBackendReceipt

from .test_production_structure_review import (
    _ArtifactWriter,
    _fake_renderer,
    _resolved_neb_request,
    _resolved_request,
)

_TOP = {"look_direction": (0, 0, -1), "up": (0, 1, 0), "parallel_scale": 8.0}


def _scene(fractional, species=("C", "O")):
    return StructureSemanticRecord.from_values(
        parser_path_id="projected-test",
        parser_version="1",
        species=species,
        pbc=(True,) * 3,
        lattice=((10, 0, 0), (2, 9, 0), (0, 0, 10)),
        fractional_coordinates=fractional,
        selective_dynamics_fixed=None,
    )


@pytest.mark.parametrize("profile", [OVITO_RENDER_PROFILE, PYVISTA_RENDER_PROFILE])
def test_occluded_carbon_still_requires_visible_oxygen(tmp_path, profile):
    scene = _scene([(0.3, 0.3, 0.4), (0.3, 0.3, 0.514)])
    assert projected_occlusions(scene, _TOP, profile) == {0: 1}
    side = dict(_TOP, look_direction=(1, 0, 0))
    assert not projected_occlusions(scene, side, profile)
    below = dict(_TOP, look_direction=(0, 0, 1))
    assert projected_occlusions(scene, below, profile) == {1: 0}
    styles = [{"species": symbol, **species_style(symbol, profile)} for symbol in scene.species]
    assert visible_atom_styles(styles, scene, _TOP, profile) == (styles[1],)
    panel = tmp_path / "blank.png"
    Image.new("RGBA", (1024, 1024), "white").save(panel)
    with pytest.raises(RenderIntegrityError, match="atom_coverage_missing:1"):
        validate_projected_render_coverage(
            panel,
            view=_TOP,
            target=(5, 5, 5),
            semantic=scene,
            profile=profile,
        )


def test_partial_overlap_shallow_depth_and_across_boundary_are_not_hidden():
    profile = OVITO_RENDER_PROFILE
    # 0.14 A lateral offset exceeds the 0.126 A allowance at a 0.45 A radius.
    for before in [(0.314, 0.3, 0.4), (0.3, 0.3, 0.47)]:
        assert not projected_occlusions(_scene([before, (0.3, 0.3, 0.5)]), _TOP, profile)
    wrapped = _scene([(0.999, 0.3, 0.4), (0.001, 0.3, 0.5)])
    assert not projected_occlusions(wrapped, _TOP, profile)
    # The middle sphere is hidden and cannot excuse the third atom.
    chain = _scene([(0.30, 0.3, 0.7), (0.31, 0.3, 0.5), (0.32, 0.3, 0.3)], ("O", "C", "Cu"))
    assert projected_occlusions(chain, _TOP, profile) == {1: 0}
    with pytest.raises(RenderIntegrityError, match="projection_basis_invalid"):
        projected_occlusions(chain, dict(_TOP, up=(0, 0, 1)), profile)
    with pytest.raises(RenderIntegrityError, match="invalid_atom_radius"):
        projected_occlusions(chain, _TOP, replace(profile, atom_radius_angstrom=0))


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("worker", "backend failed"),
        ("wrong_backend", "backend identity mismatch"),
        ("wrong_version", "backend identity mismatch"),
        ("failed_receipt", "did not complete"),
        ("missing_view", "view roster"),
        ("semantic", "semantic hash mismatch"),
        ("raw", "raw hash mismatch"),
        ("raw_drift", "hash drift"),
    ],
)
def test_dual_render_fault_cleans_only_this_attempt(tmp_path, fault, reason):
    request = _resolved_request(tmp_path)
    writer = _ArtifactWriter()
    root = tmp_path / "runs"
    root.mkdir()
    existing = root / "prior"
    existing.write_bytes(b"prior")
    normal = _fake_renderer([], request.canonical_semantic_sha256)

    def damaged(render_request, **kwargs):
        if fault == "worker":
            raise RuntimeError("test renderer unavailable")
        receipt = normal(render_request, **kwargs)
        values = receipt.model_dump(
            mode="python",
            exclude={"receipt_id", "content_sha256", "render_package_sha256"},
        )
        if fault == "wrong_backend":
            values["backend_id"] = "other"
        elif fault == "wrong_version":
            values["renderer_version"] = "different"
        elif fault == "failed_receipt":
            values["exit_status"] = "failed"
        elif fault == "missing_view":
            values["required_view_ids"] = values["required_view_ids"][:1]
            values["produced_views"] = values["produced_views"][:1]
        elif fault == "semantic":
            values["semantic_sha256"] = "0" * 64
        elif fault == "raw":
            values["raw_input_sha256"] = "0" * 64
        elif fault == "raw_drift":
            (tmp_path / "POSCAR").write_bytes(b"changed input")
        return RenderBackendReceipt.issue(**values)

    python = Path(sys.executable)
    backend = VaspDualRenderBackend(
        artifact_writer=writer,
        output_root=root,
        ovito_renderer=normal,
        pyvista_renderer=damaged,
        main_python_executable=python,
        ovito_python_executable=python,
        render_python_executable=python,
        consensus_validator=lambda *_: request.canonical_semantic_sha256,
    )
    with pytest.raises(VaspDualRenderBackendError, match=reason):
        backend.run(request)
    assert writer.calls == []
    assert list(root.iterdir()) == [existing] and existing.read_bytes() == b"prior"


def test_neb_checks_earlier_images_again_before_storing_path(tmp_path):
    request, writer = _resolved_neb_request(tmp_path)
    prior_writes = list(writer.calls)
    by_hash = {img.raw_source_binding.sha256: img.semantic_sha256 for img in request.image_sequence}
    normal = _fake_renderer([], lambda row: by_hash[row.raw_input_sha256])

    def late_change(render_request, **kwargs):
        receipt = normal(render_request, **kwargs)
        if Path(render_request.raw_source_locator).parent.name == "02":
            (tmp_path / "00" / "POSCAR").write_bytes(b"superseded input")
        return receipt

    python = Path(sys.executable)
    backend = VaspDualRenderBackend(
        artifact_writer=writer,
        output_root=tmp_path / "renders",
        ovito_renderer=normal,
        pyvista_renderer=late_change,
        main_python_executable=python,
        ovito_python_executable=python,
        render_python_executable=python,
        consensus_validator=lambda _path, digest, *_: by_hash[digest],
    )
    with pytest.raises(VaspDualRenderBackendError, match="hash drift:00"):
        backend.run(request)
    assert not any((tmp_path / "renders").iterdir())
    assert prior_writes == writer.calls


@pytest.mark.parametrize("flags", ["F T F", "T T T"])
def test_explicit_direct_flags_on_cartesian_position_match_both_parsers(tmp_path, flags):
    raw = (
        "Cu\n1.0\n4 0 0\n2 5 0\n1 2 8\nCu\n1\nSelective dynamics\nCartesian\n"
        f"1 2 3 {flags}\n"
    ).encode()
    path = tmp_path / "POSCAR"
    path.write_bytes(raw)
    digest = sha256(raw).hexdigest()
    ase = parse_ase_vasp_semantic(path, expected_sha256=digest)
    pmg = parse_pymatgen_vasp_semantic(path, expected_sha256=digest)
    assert ase.core_semantic_sha256() == pmg.core_semantic_sha256()
    expected = tuple(item == "F" for item in flags.split())
    assert ase.selective_dynamics_fixed == pmg.selective_dynamics_fixed == (expected,)
    # VASP 4 files may be converted when ASE can resolve their symbols,
    # but lack the on-disk species evidence required for this review.
    legacy = raw.replace(b"Cu\n1\nSelective", b"1\nSelective")
    assert validate_vasp_selective_flags(legacy.splitlines()) == [flags.encode().split()]
    with pytest.raises(SemanticComparisonError, match="vasp4_species_evidence_required"):
        validate_vasp_selective_flags(legacy.splitlines(), require_species=True)


@pytest.mark.parametrize("flags", [b"T F", b"Y N T", b"t f t", b""])
def test_malformed_or_incomplete_direct_flags_do_not_become_mobile(flags):
    raw = b"Cu\n1\n4 0 0\n0 4 0\n0 0 4\nCu\n1\nSelective\nDirect\n0 0 0 " + flags
    with pytest.raises(SemanticComparisonError, match="invalid_selective_dynamics_flags"):
        validate_vasp_selective_flags(raw.splitlines())
