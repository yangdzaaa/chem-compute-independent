from __future__ import annotations

import hashlib
from copy import deepcopy
from io import StringIO

import pytest
from ase.io import read
from chem_compute_vasp.modeling import (
    LocalStructureSnapshot,
    NebCandidatePath,
    NebInterpolationRequest,
    build_neb_candidate_path,
    interpolate_neb_candidates,
    review_neb_candidate_path,
)


def _request(*, custom_identity: bool = False) -> NebInterpolationRequest:
    initial = LocalStructureSnapshot.from_payload(
        structure_id="initial",
        species=("H", "Cu", "H"),
        lattice_angstrom=((10, 0, 0), (0, 10, 0), (0, 0, 10)),
        fractional_coordinates=((0.1, 0.1, 0.1), (0.4, 0.4, 0.4), (0.8, 0.8, 0.8)),
    )
    if custom_identity:
        initial = initial.model_copy(
            update={
                "atom_identity": tuple(
                    atom.model_copy(update={"role": f"atom-{index}", "source_index": index + 10})
                    for index, atom in enumerate(initial.atom_identity)
                )
            }
        )
    final = initial.model_copy(
        update={
            "structure_id": "final",
            "fractional_coordinates": ((0.14, 0.1, 0.1), (0.4, 0.4, 0.4), (0.84, 0.8, 0.8)),
        }
    )
    return NebInterpolationRequest(
        request_id="path-test",
        initial_structure=initial,
        final_structure=final,
        intermediate_image_count=2,
    )


def test_explicit_shortest_periodic_interpolation():
    req = _request()
    final = req.final_structure.model_copy(update={"fractional_coordinates": (
        (.95, .1, .1), (.4, .4, .4), (.84, .8, .8))})
    data = req.model_dump(mode="python")
    data.update(final_structure=final, shortest_cartesian=True)
    images = interpolate_neb_candidates(NebInterpolationRequest.model_validate(data))
    assert images[0].structure.fractional_coordinates[0][0] == pytest.approx(.05)


def _path() -> NebCandidatePath:
    request = _request()
    return build_neb_candidate_path(request, interpolate_neb_candidates(request))


def test_neb_candidate_path_retains_endpoints_image_order_and_exact_poscar_hashes() -> None:
    path = _path()
    reviewed = review_neb_candidate_path(path)
    assert reviewed["status"] == "ok"
    assert reviewed["path_sha256"] == path.content_sha256
    assert path.initial_structure.structure_id == "initial"
    assert path.final_structure.structure_id == "final"
    assert [image["image_id"] for image in reviewed["images"]] == ["00", "01", "02", "03"]
    assert [image["role"] for image in reviewed["images"]] == [
        "initial",
        "internal",
        "internal",
        "final",
    ]
    for image in reviewed["images"]:
        raw = image["poscar_content"].encode()
        assert hashlib.sha256(raw).hexdigest() == image["sha256"]
        atoms = read(StringIO(image["poscar_content"]), format="vasp")
        assert atoms.get_chemical_symbols() == ["H", "Cu", "H"]
    assert reviewed["evidence"]["image_ids"] == ["00", "01", "02", "03"]
    assert reviewed["evidence"]["barrier_qualification_performed"] is False
    assert reviewed["scientific_success"] is False
    assert reviewed["publication_ready"] is False
    assert NebCandidatePath.model_validate_json(path.model_dump_json()) == path


def test_neb_interpolation_preserves_atom_identity_into_path_review() -> None:
    request = _request(custom_identity=True)
    candidates = interpolate_neb_candidates(request)
    for candidate in candidates:
        assert candidate.structure.constraints == request.initial_structure.constraints
        assert candidate.structure.atom_identity == request.initial_structure.atom_identity
    review = review_neb_candidate_path(build_neb_candidate_path(request, candidates))
    assert review["status"] == "ok"


@pytest.mark.parametrize("shortest_cartesian", [False, True])
def test_neb_interpolation_preserves_stationary_atoms_into_vasp_images(shortest_cartesian):
    request = _request()
    request = request.model_copy(
        update={
            "shortest_cartesian": shortest_cartesian,
            "initial_structure": request.initial_structure.model_copy(
                update={"constraints": ((1,),)}
            ),
            "final_structure": request.final_structure.model_copy(update={"constraints": ((1,),)}),
        }
    )
    path = build_neb_candidate_path(request, interpolate_neb_candidates(request))
    review = review_neb_candidate_path(path)
    assert review["status"] == "ok"
    for image in review["images"]:
        atoms = read(StringIO(image["poscar_content"]), format="vasp")
        assert atoms.constraints[0].index.tolist() == [1]
        assert atoms.positions[1] == pytest.approx([4, 4, 4])


def test_neb_refuses_moving_fixed_atom_and_different_identity_before_interpolation():
    request = _request()
    changed = request.model_copy(update={
        name: getattr(request, name).model_copy(update={"constraints": ((0,),)})
        for name in ("initial_structure", "final_structure")
    })
    with pytest.raises(ValueError, match="fixed_atom_moved"):
        interpolate_neb_candidates(changed)
    changed = request.model_copy(update={"final_structure": _request(custom_identity=True).final_structure})
    with pytest.raises(ValueError, match="map_endpoint_atom_identities"):
        interpolate_neb_candidates(changed)


@pytest.mark.parametrize(
    ("mutate", "blocker"),
    [
        (lambda value: value["candidates"].pop(), "neb_candidate_image_count_mismatch"),
        (lambda value: value["candidates"].reverse(), "neb_candidate_image_lineage_mismatch"),
        (
            lambda value: value["candidates"][0].update(output_sha256="a" * 64),
            "neb_candidate_output_hash_mismatch",
        ),
        (
            lambda value: value["candidates"][0].update(input_sha256="a" * 64),
            "neb_candidate_input_hash_mismatch",
        ),
        (lambda value: value.update(content_sha256="a" * 64), "neb_candidate_path_hash_mismatch"),
        (
            lambda value: value["request"]["final_structure"]["fractional_coordinates"][
                0
            ].__setitem__(0, 0.2),
            "content_sha256 does not match",
        ),
        (
            lambda value: value["candidates"][0]["structure"]["fractional_coordinates"][
                0
            ].__setitem__(0, 0.2),
            "content_sha256 does not match",
        ),
    ],
)
def test_neb_candidate_path_rejects_changed_count_order_and_hashes(mutate, blocker: str) -> None:
    payload = deepcopy(_path().model_dump(mode="json"))
    mutate(payload)
    reviewed = review_neb_candidate_path(payload)
    assert reviewed["status"] == "blocked"
    assert blocker in reviewed["validation_error"]
    assert reviewed["images"] == []


@pytest.mark.parametrize("kind", ["atom_count", "species_order", "identity"])
def test_neb_candidate_path_rejects_reissued_incompatible_endpoint(kind: str) -> None:
    path = _path()
    final = path.final_structure
    if kind == "atom_count":
        final = LocalStructureSnapshot.from_payload(
            structure_id="final",
            species=("H",),
            lattice_angstrom=final.lattice_angstrom,
            fractional_coordinates=((0.14, 0.1, 0.1),),
        )
    elif kind == "species_order":
        final = LocalStructureSnapshot.from_payload(
            structure_id="final",
            species=("H", "H", "Cu"),
            lattice_angstrom=final.lattice_angstrom,
            fractional_coordinates=final.fractional_coordinates,
        )
    else:
        final = final.model_copy(update={"constraints": ((1,),)})
    payload = path.model_dump(mode="json")
    payload["request"]["final_structure"] = final.model_dump(mode="json")
    reviewed = review_neb_candidate_path(payload)
    assert reviewed["status"] == "blocked"
    expected = "atom_identity" if kind == "identity" else kind
    assert f"neb_endpoint_{expected}" in reviewed["validation_error"]


def test_neb_candidate_review_uses_existing_geometry_thresholds() -> None:
    request = _request()
    request = request.model_copy(update={"final_structure": request.initial_structure})
    reviewed = review_neb_candidate_path(
        build_neb_candidate_path(request, interpolate_neb_candidates(request))
    )
    assert reviewed["status"] == "blocked"
    assert "vasp.neb.duplicate_image" in reviewed["blockers"]
    assert reviewed["evidence"]["profile_ref"]["ref_id"] == "vasp.neb.structure-review.v1"


@pytest.mark.parametrize("clearance,blocked", [(0.0, True), (0.59, True), (0.61, False)])
def test_neb_segment_contact_across_periodic_image_in_skew_cell(clearance, blocked):
    # a points along Cartesian y. H goes from 9 to 12 A, O from 11.7
    # to 8.7 A in the adjacent image. Their closest pass is 35% of
    # the way from 01 to 02, not at a sampled point or the midpoint.
    def endpoint(label, h, o):
        return LocalStructureSnapshot.from_payload(
            structure_id=label, species=["H", "O", "Cu"],
            lattice_angstrom=[[0, 10, 0], [-10, 2, 0], [0, 0, 10]],
            fractional_coordinates=[
                [h, 0.5, 0.5], [o, 0.5, 0.5 + clearance / 10], [0, 0, 0],
            ],
            constraints=[[2]],
        )

    req = NebInterpolationRequest(
        request_id="crossing",
        initial_structure=endpoint("a", 0.90, 0.17),
        final_structure=endpoint("b", 0.20, 0.87),
        intermediate_image_count=2, shortest_cartesian=True,
    )
    review = review_neb_candidate_path(build_neb_candidate_path(req, interpolate_neb_candidates(req)))
    assert all(row["minimum_distance_angstrom"] >= 0.69 for row in review["evidence"]["image_metrics"])
    if not blocked:
        assert review["status"] == "ok"
        return
    assert review["blockers"] == ["vasp.neb.linear_segment_collision"]
    finding, = review["findings"]
    assert finding["affected_image_ids"] == ["01", "02"]
    assert finding["affected_atom_ids"] == [0, 1]
    metrics = dict(finding["metrics"])
    assert float(metrics["fraction_from_previous"]) == pytest.approx(0.35)
    assert float(metrics["minimum_distance_angstrom"]) == pytest.approx(clearance, abs=1e-10)


def test_neb_exact_collision_at_sample_retains_zero_distance():
    def endpoint(label, h, o):
        return LocalStructureSnapshot.from_payload(
            structure_id=label, species=["H", "O"],
            lattice_angstrom=[[8, 0, 0], [0, 8, 0], [0, 0, 8]],
            fractional_coordinates=[[h, 0, 0], [o, 0, 0]],
        )

    req = NebInterpolationRequest(
        request_id="node",
        initial_structure=endpoint("a", 0.25, 0.5),
        final_structure=endpoint("b", 0.5, 0.25),
        intermediate_image_count=1,
    )
    review = review_neb_candidate_path(build_neb_candidate_path(req, interpolate_neb_candidates(req)))
    assert "vasp.neb.interatomic_collision" in review["blockers"]
    assert review["evidence"]["image_metrics"][1]["minimum_distance_angstrom"] == 0


def test_neb_raw_multicell_step_cannot_hide_behind_short_mic():
    def endpoint(label, h):
        return LocalStructureSnapshot.from_payload(
            structure_id=label, species=["H"],
            lattice_angstrom=[[10, 0, 0], [0, 10, 0], [0, 0, 10]],
            fractional_coordinates=[[h, 0, 0]],
        )

    for shortest in (False, True):
        req = NebInterpolationRequest(
            request_id="multicell",
            initial_structure=endpoint("a", 0.1),
            final_structure=endpoint("b", 2.2),
            intermediate_image_count=1,
            shortest_cartesian=shortest,
        )
        review = review_neb_candidate_path(build_neb_candidate_path(req, interpolate_neb_candidates(req)))
        if shortest:
            assert review["status"] == "ok"
        else:
            assert review["blockers"] == ["vasp.neb.adjacent_displacement"]
            assert float(dict(review["findings"][0]["metrics"])["linear_step_angstrom"]) == pytest.approx(10.5)
