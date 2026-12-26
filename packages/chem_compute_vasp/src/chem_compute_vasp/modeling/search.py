from __future__ import annotations

import random
from collections.abc import Iterator
from contextlib import contextmanager
from threading import Lock

from pydantic import Field, model_validator

from chem_compute_vasp.modeling.adapters import deduplicate_snapshots, snapshot_from_pymatgen
from chem_compute_vasp.modeling.common import (
    LocalModelCandidate,
    ModelingRequestBase,
    dependency_version,
    require_dependency,
)

_PYXTAL_RNG_LOCK = Lock()


@contextmanager
def _pyxtal_rng(seed: int) -> Iterator[None]:
    """PyXtal 0.6.7's atomic generator uses both module RNGs despite its seed argument."""
    import numpy as np

    with _PYXTAL_RNG_LOCK:
        python_state, numpy_state = random.getstate(), np.random.get_state()
        try:
            random.seed(seed)
            np.random.seed(seed % (2**32))
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)


class CrystalSearchRequest(ModelingRequestBase):
    species: tuple[str, ...] = Field(min_length=1)
    atom_counts: tuple[int, ...] = Field(min_length=1)
    space_group: int = Field(default=1, ge=1, le=230)
    candidate_count: int = Field(default=4, ge=1, le=128)
    random_seed: int = 0

    @model_validator(mode="after")
    def validate_counts(self) -> CrystalSearchRequest:
        if len(self.species) != len(self.atom_counts) or any(
            count < 1 for count in self.atom_counts
        ):
            raise ValueError("species and atom_counts must align and contain positive counts")
        return self


def generate_crystal_candidates(
    request: CrystalSearchRequest,
) -> tuple[LocalModelCandidate, ...]:
    """Generate bounded pyxtal candidates; ranking and VASP validation remain downstream."""
    request.validate_decisions()
    require_dependency("pyxtal")
    from pyxtal import pyxtal

    snapshots = []
    for index in range(request.candidate_count):
        seed = request.random_seed + index
        with _pyxtal_rng(seed):
            crystal = pyxtal()
            crystal.from_random(
                dim=3,
                group=request.space_group,
                species=list(request.species),
                numIons=list(request.atom_counts),
                seed=seed,
            )
        if not crystal.valid:
            continue
        snapshots.append(
            snapshot_from_pymatgen(
                crystal.to_pymatgen(),
                structure_id=f"{request.request_id}.search-{index:04d}",
            )
        )
    unique = deduplicate_snapshots(snapshots)
    return tuple(
        LocalModelCandidate.issue(
            candidate_id=f"{snapshot.structure_id}.candidate",
            operation="crystal_structure_search_candidate",
            source_structure_ref=request.request_id,
            structure=snapshot,
            decision_context=request.decision_context,
            algorithm_id="pyxtal.pyxtal.from_random+StructureMatcher",
            algorithm_version=dependency_version("pyxtal"),
            input_payload=request.model_dump(mode="json", exclude={"decision_context"}),
            warnings=(
                "search_candidates_require_calculator_preoptimization_and_vasp_re_evaluation",
            ),
            metadata={
                "space_group": request.space_group,
                "random_seed": request.random_seed,
                "generation_seed": request.random_seed + int(snapshot.structure_id.rsplit("-", 1)[1]),
                "candidate_count_requested": request.candidate_count,
            },
        )
        for snapshot in unique
    )
