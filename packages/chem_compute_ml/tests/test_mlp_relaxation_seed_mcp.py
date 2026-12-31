"""A real ASE/FIRE run with an analytic CPU potential, not neural model inference."""

from collections.abc import Callable
from copy import deepcopy
from hashlib import sha256
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.lj import LennardJones
from ase.io import read
from chem_compute_core.runtime_support import JsonDict
from chem_compute_ml.mlp_dynamics import RelaxationSettings
from chem_compute_ml.mlp_fitting_data import digest
from chem_compute_ml.mlp_registered import _relax_registered_calculator
from chem_compute_ml.mlp_workflow import _receipt_bytes
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_ml.tests.test_acquisition_continuation import workflow as workflow
from packages.chem_compute_ml.tests.test_acquisition_round_budget import Invoke


def _fire(variable: bool = False) -> JsonDict:
    settings = RelaxationSettings.model_validate(dict(
        geometry=dict(
            species=["Si", "O", "Si", "Si"], positions_angstrom=[[0,0,0], [2.4,0,0], [0,2.35,0], [0,0,2.5]],
            cell_angstrom=[[9.,0,0], [.25,9.,0], [0,0,10.]], pbc=[True]*3,
        ),
        electronic_state=dict(charge=0, multiplicity=1), fixed_indices=[] if variable else [1,3],
        cell_mode="variable" if variable else "fixed", steps=2, max_step_angstrom=.05,
        fmax_ev_per_angstrom=1e-7, stress_fmax_ev_per_angstrom3=1e-8 if variable else None,
    ))
    run: Callable[..., JsonDict] = _relax_registered_calculator
    make: Callable[..., Any] = LennardJones
    return run(
        SimpleNamespace(settings=settings), make(epsilon=.1, sigma=2., rc=4.5),
        digest(["ASE-LJ", .1, 2., 4.5]), {}, {}, dict(device="cpu", load_seconds=0., resources={}),
        dict(min_distance_angstrom=1.), dict(applicability="analytic fixture"),
    )


def test_relaxed_structure_to_input_preview(workflow: tuple[Path, Invoke, Invoke, Invoke]) -> None:
    project, _, _, route = workflow
    source = project / "fire.json"
    encode: Callable[..., bytes] = _receipt_bytes

    def inspect(result: JsonDict, **options: Any) -> JsonDict:
        content = encode(result, operation="relax", request_sha256=digest("fixture"))
        source.write_bytes(content)
        request = dict(
            operation="inspect", receipt=dict(path=str(source), sha256=sha256(content).hexdigest()),
            section="relaxation_seed", **options,
        )
        return route(dict(server="ml-train", tool="mlp_read_receipt",
                          arguments=dict(project_root=str(project), request=request)))

    result = _fire()
    assert result["status"] == "partial" and result["completed_steps"] == 2
    preview = skill_example(
        "chem-ml-real-compute-runbook", "mlp_read_receipt", case="relaxation-seed",
    )["request"]["seed_preview"]
    reply = inspect(result, seed_preview=preview)
    assert "value" in reply, str(reply)[:500]
    seed = reply["value"]
    assert not seed["optimizer_converged"] and seed["relaxation_status"] == "partial"
    assert seed["electronic_state"] == dict(charge=0, multiplicity=1)
    assert not seed["electronic_state_encoded_in_poscar"] and not seed["submission_requested"]
    mapping = seed["atom_mapping"]
    assert mapping["output_to_source"] == [0,2,3,1] and mapping["source_to_output"] == [0,3,1,2]
    assert mapping["potcar_order"] == ["Si", "O"]
    assert seed["output_fixed_indices"] == [2,3] and seed["source_fixed_indices"] == [1,3]
    poscar = seed["poscar_content"]
    assert sha256(poscar.encode()).hexdigest() == seed["structure_sha256"]
    atoms = read(StringIO(poscar), format="vasp")
    assert isinstance(atoms, Atoms)
    np.testing.assert_allclose(
        atoms.positions[mapping["source_to_output"]], result["frames"][0]["geometry"]["positions_angstrom"],
        rtol=0, atol=1e-12,
    )
    assert atoms.constraints[0].get_indices().tolist() == [2,3] and atoms.calc is None
    output = project / "seed.POSCAR"
    output.write_bytes(poscar.encode())
    canonical = route(dict(server="structure", tool="structure_prepare_canonical_package", arguments=dict(
        task_family="relax", structure_path=str(output), **seed["canonical_parameters"],
    )))["structure_package"]
    assert canonical["canonical_object"]["structure_hash"] == "sha256:" + seed["structure_sha256"]
    assert canonical["canonical_object"]["charge"] == 0
    assert canonical["canonical_object"]["spin_multiplicity"] == 1
    params = seed["application_plan"]["preview_parameters"]
    destination = project / "not-created"
    body: JsonDict = dict(server="vasp", tool="vasp_input_bundle_compile",
                arguments=dict(workdir=str(destination), **params))
    compiled = route(body)
    assert compiled["status"] == "preview", str(compiled)[:650]
    assert compiled["structure_identity"]["planned_sha256"] == seed["structure_sha256"]
    assert "2 2 1" in compiled["files"]["KPOINTS"]["content"]
    assert not destination.exists() and not compiled["submit_handoff"]
    body["arguments"]["poscar_content"] += "\n"
    assert "structure_identity_changed" in route(body)["blockers"]
    assert inspect(result, seed_preview=dict(preview, kpoints=[2,2,2]))["code"] == "nonperiodic_mesh_must_be_one"
    changed = deepcopy(result)
    changed["frames"][0]["geometry"]["positions_angstrom"][0][1] += .01
    assert inspect(changed)["code"] == "relaxation_endpoint_mismatch"
    assert inspect(dict(result, status="stopped"))["code"] == "no_accepted_relaxation_endpoint"
    charged = inspect(dict(result, electronic_state=dict(charge=2, multiplicity=1)), seed_preview=preview)["value"]
    assert charged["preview_blockers"] and "application_plan" not in charged
    assert charged["canonical_parameters"]["charge"] == 2
    assert "charge" not in inspect(dict(result, electronic_state=None))["value"]["canonical_parameters"]
    variable = _fire(variable=True)
    endpoint = inspect(variable)["value"]
    assert endpoint["cell_mode"] == "variable"
    assert endpoint["cell_angstrom"] != seed["cell_angstrom"]
    relaxed = read(StringIO(endpoint["poscar_content"]), format="vasp")
    assert isinstance(relaxed, Atoms)
    np.testing.assert_allclose(relaxed.cell.array, variable["frames"][0]["geometry"]["cell_angstrom"], atol=1e-12)
