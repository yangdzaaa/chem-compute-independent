"""Physical and provenance checks of the local modeling handoffs."""

from __future__ import annotations

import random
from io import StringIO

import numpy as np
import pytest
from chem_compute_vasp.modeling import (
    CandidateRankingRequest,
    CrystalSearchRequest,
    DefectModelingRequest,
    ElasticAnalysisRequest,
    ElasticStrainRequest,
    GeneticSearchRequest,
    LocalStructureSnapshot,
    analyze_elastic_stress_strain,
    build_elastic_strain_candidates,
    deserialize_genetic_search_session,
    enumerate_defect_candidates,
    generate_crystal_candidates,
    run_genetic_search,
    serialize_genetic_search_session,
)
from chem_compute_vasp.modeling.specialized import (
    SPECIALIZED_POLICY,
    build_specialized_series,
    specialized_analysis_calls,
)
from packages.chem_compute_vasp.tests.test_local_modeling import _context


def _cu() -> LocalStructureSnapshot:
    return LocalStructureSnapshot.from_payload(
        structure_id="cu-fcc",
        species=["Cu"] * 4,
        lattice_angstrom=(np.eye(3) * 3.6).tolist(),
        fractional_coordinates=[[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]],
    )


def _genetic_request() -> GeneticSearchRequest:
    first = _cu()
    second = first.model_copy(
        update={
            "structure_id": "cu-rattled",
            "fractional_coordinates": ((0.01, 0.02, 0.03), *first.fractional_coordinates[1:]),
        }
    )
    return GeneticSearchRequest(
        request_id="cu-ga",
        decision_context=_context(),
        initial_structures=(first, second),
        population_size=2,
        generations=1,
        random_seed=11,
        crossover_probability=0,
        mutation_probability=1,
        fitness_calculator_ref="test",
        fitness_calculator_version="1",
        fitness_model_ref="test",
        fitness_model_version="1",
        fitness_model_sha256="b" * 64,
    )


def test_checkpoint_restores_elites_and_rng_instead_of_only_the_last_children():
    pytest.importorskip("ase_ga")
    request = _genetic_request()
    extended = request.model_copy(update={"generations": 3})

    def score(snapshot):
        # A tied fitness must keep the original parents by stable selection.
        return 0.0

    checkpoint = run_genetic_search(request, fitness=score)
    restored = deserialize_genetic_search_session(serialize_genetic_search_session(checkpoint))
    replayed = run_genetic_search(extended, fitness=score, resume_from=restored)
    expected = run_genetic_search(extended, fitness=score)
    assert [r.parent_candidate_ids for r in replayed.candidates] == [
        r.parent_candidate_ids for r in expected.candidates
    ]
    assert replayed.checkpoint_sha256 == expected.checkpoint_sha256
    with pytest.raises(ValueError, match="checkpoint"):
        run_genetic_search(
            extended,
            fitness=score,
            resume_from=restored.model_copy(update={"candidates": restored.candidates[:-1]}),
        )


@pytest.mark.parametrize("change", ["composition", "pbc", "constraints", "cell"])
def test_incompatible_ga_parents_fail_before_calling_an_operator(change):
    request = _genetic_request()
    first, other = request.initial_structures
    kwargs = {
        "composition": {"species": ["Ag"] * 4, "atom_identity": None},
        "pbc": {"pbc": (True, True, False)},
        "constraints": {"constraints": ((2,),)},
        "cell": {"lattice_angstrom": (np.eye(3) * 3.7).tolist()},
    }[change]
    second = other.model_copy(update=kwargs)
    with pytest.raises(ValueError, match=r"composition|cells|frozen"):
        GeneticSearchRequest.model_validate(
            {
                **request.model_dump(),
                "crossover_probability": 0.6,
                "initial_structures": (first, second),
            }
        )


def test_explicit_cartesian_gradients_fit_skew_cell_host_corrected_stresses():
    pytest.importorskip("pymatgen")
    from ase.io.vasp import read_vasp

    # Primitive fcc Cu. Lattice directions are not Cartesian directions.
    cell = (np.ones((3, 3)) - np.eye(3)) * 1.8
    host = LocalStructureSnapshot.from_payload(
        structure_id="primitive",
        species=["Cu"],
        lattice_angstrom=cell.tolist(),
        fractional_coordinates=[[0.25, 0.125, 0.375]],
    )
    gradients = []
    for i, j in [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]:
        deformation = np.eye(3)
        deformation[i, j] = deformation[j, i] = 0.02 if i != j else 1.02
        gradients.append(deformation)
    defaults = dict(
        request_id="primitive-strain",
        source_structure=host.model_dump(mode="json"),
        strain_matrices=np.asarray(gradients).tolist(),
    )
    parameters = {"policy": SPECIALIZED_POLICY}
    with pytest.raises(ValueError, match="axis_aligned_cubic"):
        build_specialized_series("elastic", defaults, parameters)
    legacy = build_elastic_strain_candidates(ElasticStrainRequest(**defaults))
    np.testing.assert_allclose(legacy[0].structure.lattice_angstrom, gradients[0] @ cell)
    assert not np.allclose(legacy[0].structure.lattice_angstrom, cell @ gradients[0].T)
    request = dict(defaults, deformation_convention="cartesian")
    entries = build_specialized_series("elastic", request, parameters)
    observations = []
    offset = np.array([[2.0, 0.1, 0], [0.1, 0.2, 0], [0, 0, -1.0]])
    for entry, gradient in zip(entries, [np.eye(3), *gradients], strict=True):
        atoms = read_vasp(StringIO(entry["poscar"]))
        np.testing.assert_allclose(atoms.cell.array, cell @ gradient.T, atol=1e-14)
        np.testing.assert_allclose(
            atoms.get_scaled_positions(wrap=False), host.fractional_coordinates
        )
        # Derive the strain independently from the cell read back from POSCAR.
        epsilon = np.linalg.solve(cell, atoms.cell.array).T - np.eye(3)
        stress = offset + 80 * epsilon + 60 * np.trace(epsilon) * np.eye(3)
        observations.append({"metadata": entry["metadata"], "stress": stress.tolist()})
    [(tool, arguments)] = specialized_analysis_calls("elastic", request, parameters, observations)
    assert tool == "vasp_modeling_elastic_analyze"
    result = analyze_elastic_stress_strain(ElasticAnalysisRequest(**arguments))
    assert result.fit_rmse_gpa < 1e-10
    assert result.bulk_modulus_gpa == pytest.approx(60 + 80 / 3)
    assert result.shear_modulus_gpa == pytest.approx(40)
    with pytest.raises(ValueError, match="series_order"):
        specialized_analysis_calls(
            "elastic", request, parameters, [observations[0], *observations[:0:-1]]
        )


@pytest.mark.parametrize("kind", ["vacancy", "substitution"])
def test_defects_map_frozen_sites_by_source_index_and_keep_images(kind):
    host = _cu()
    coordinates = list(host.fractional_coordinates)
    coordinates[2] = (1.5, 0.0, 0.5)
    fixed = LocalStructureSnapshot.from_payload(
        structure_id="frozen",
        species=host.species,
        lattice_angstrom=host.lattice_angstrom,
        fractional_coordinates=coordinates,
        constraints=[[1, 3]],
        pbc=(True, True, False),
    )
    request = DefectModelingRequest(
        request_id="defects",
        source_structure=fixed,
        defect_kind=kind,
        target_species="Cu",
        substitute_species="Ni" if kind == "substitution" else None,
    )
    candidates = enumerate_defect_candidates(request)
    assert len(candidates) == 4
    for index, candidate in enumerate(candidates):
        structure = candidate.structure
        assert structure.pbc == fixed.pbc
        assert candidate.metadata["source_index"] == index
        assert not candidate.metadata["symmetry_reduced"]
        expected = [i for i in range(4) if i != index or kind == "substitution"]
        assert [i.source_index for i in structure.atom_identity] == expected
        assert [expected[i] for i in structure.constraints[0]] == [
            i for i in expected if i in (1, 3)
        ]
        assert list(structure.fractional_coordinates) == [coordinates[i] for i in expected]
        if kind == "substitution":
            assert structure.species[index] == "Ni"


@pytest.mark.parametrize("score", [np.inf, -np.inf, np.nan, "1.03", True, None])
def test_ranking_requires_actual_finite_numbers(score):
    with pytest.raises(ValueError):
        CandidateRankingRequest(
            request_id="rank",
            candidate_scores_ev={"seed": score},
            ranking_policy_ref="energy",
        )


def test_crystal_search_seed_restores_both_rng_states():
    pytest.importorskip("pyxtal")
    request = CrystalSearchRequest(
        request_id="seed",
        species=("Cu",),
        atom_counts=(4,),
        space_group=1,
        candidate_count=2,
        random_seed=25,
    )
    before = random.getstate(), np.random.get_state()
    first = generate_crystal_candidates(request)
    second = generate_crystal_candidates(request)
    assert first and first == second
    assert first[0].metadata["generation_seed"] == 25
    assert random.getstate() == before[0]
    after = np.random.get_state()
    np.testing.assert_array_equal(after[1], before[1][1])
    assert after[2:] == before[1][2:]
