"""A real ASE/FIRE run with an analytic CPU potential, not neural model inference."""

import json
from collections.abc import Callable
from copy import deepcopy
from hashlib import sha256
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.lj import LennardJones
from ase.io import read, write
from chem_compute_core.runtime_support import JsonDict
from chem_compute_ml.mlp_dynamics import RelaxationSettings
from chem_compute_ml.mlp_fitting_data import digest
from chem_compute_ml.mlp_registered import _relax_registered_calculator
from chem_compute_ml.mlp_workflow import _receipt_bytes
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_ml.tests.test_acquisition_continuation import workflow as workflow
from packages.chem_compute_ml.tests.test_acquisition_round_budget import Invoke


def _fire(variable: bool = False, fmax: float = 1e-7) -> JsonDict:
    settings = RelaxationSettings.model_validate(dict(
        geometry=dict(
            species=["Si", "O", "Si", "Si"], positions_angstrom=[[0,0,0], [2.4,0,0], [0,2.35,0], [0,0,2.5]],
            cell_angstrom=[[9.,0,0], [.25,9.,0], [0,0,10.]], pbc=[True]*3,
        ),
        electronic_state=dict(charge=0, multiplicity=1), fixed_indices=[] if variable else [1,3],
        cell_mode="variable" if variable else "fixed", steps=2, max_step_angstrom=.05,
        fmax_ev_per_angstrom=fmax, stress_fmax_ev_per_angstrom3=1e-8 if variable else None,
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
    legacy = {k: v for k, v in result.items() if k not in {"initial_settings", "initial_structure_sha256"}}
    charged = inspect(dict(legacy, electronic_state=dict(charge=2, multiplicity=1)), seed_preview=preview)["value"]
    assert charged["preview_blockers"] and "application_plan" not in charged
    assert charged["canonical_parameters"]["charge"] == 2
    assert "charge" not in inspect(dict(legacy, electronic_state=None))["value"]["canonical_parameters"]
    variable = _fire(variable=True)
    endpoint = inspect(variable)["value"]
    assert endpoint["cell_mode"] == "variable"
    assert endpoint["cell_angstrom"] != seed["cell_angstrom"]
    relaxed = read(StringIO(endpoint["poscar_content"]), format="vasp")
    assert isinstance(relaxed, Atoms)
    np.testing.assert_allclose(relaxed.cell.array, variable["frames"][0]["geometry"]["cell_angstrom"], atol=1e-12)


def test_review_mixed_receipts_before_seed_preview(workflow: tuple[Path, Invoke, Invoke, Invoke]) -> None:
    project, _, _, route = workflow
    encode: Callable[..., bytes] = _receipt_bytes

    def pin(name: str, result: JsonDict) -> JsonDict:
        payload = encode(result, operation="relax", request_sha256=digest(name))
        path = project / (name + ".json")
        path.write_bytes(payload)
        return dict(sample_id=name, receipt=dict(path=str(path), sha256=sha256(payload).hexdigest()))

    def call(request: JsonDict) -> JsonDict:
        return route(dict(server="ml-train", tool="mlp_read_receipt",
                          arguments=dict(project_root=str(project), request=request)))

    partial = _fire()
    variable = _fire(variable=True)
    accepted = _fire(fmax=.186)
    initial = partial["initial_structure_sha256"]
    assert accepted["converged"] and accepted["initial_structure_sha256"] == initial
    legacy = {k: v for k, v in accepted.items() if k not in {"initial_settings", "initial_structure_sha256"}}
    stale = pin("stale", accepted)
    Path(stale["receipt"]["path"]).write_bytes(b"changed")
    original = pin("expected", accepted)
    request = skill_example("chem-ml-real-compute-runbook", "mlp_read_receipt", case="review-seeds")["request"]
    request["samples"] = [
        dict(sample_id="missing", receipt=None), stale,
        pin("old", legacy), pin("stopped", dict(partial, status="stopped")),
        pin("wrong-state", dict(accepted, electronic_state=dict(charge=2, multiplicity=1))),
        dict(pin("wrong-input", accepted), expected_initial_structure_sha256=variable["initial_structure_sha256"]),
        pin("threshold", partial), pin("cell", variable),
        dict(original, expected_initial_structure_sha256=initial),
    ]
    request["limits"] = dict(min_distance_angstrom=2.3425, max_displacement_angstrom=.01, max_principal_strain=.0006)
    review = call(request)
    assert "records" in review, str(review)[:500]
    assert review["counts"] == dict(unavailable=6, review=2, preview_available=1)
    rows = review["records"]
    assert [row["sample_id"] for row in rows] == [r["sample_id"] for r in request["samples"]]
    assert not any("inspect_request" in row for row in rows[:-1])
    assert rows[1]["reasons"] == ["mlp_source_digest_mismatch"]
    assert rows[2]["reasons"] == ["initial_settings_unavailable"]
    assert rows[4]["reasons"] == ["relaxation_input_endpoint_mismatch"]
    assert rows[5]["reasons"] == ["initial_structure_pin_mismatch"]
    assert rows[6]["reasons"] == ["force_threshold_not_met"]
    cell = rows[7]
    assert {"large_cell_strain", "short_final_contact", "stress_threshold_not_met"} <= set(cell["reasons"])
    start = variable["initial_settings"]["geometry"]
    end = variable["frames"][0]["geometry"]
    a, b = np.array(start["cell_angstrom"]), np.array(end["cell_angstrom"])
    delta = np.array(end["positions_angstrom"]) - np.array(start["positions_angstrom"]) @ np.linalg.inv(a) @ b
    assert cell["max_nonaffine_displacement_angstrom"] == pytest.approx(np.linalg.norm(delta, axis=1).max())
    assert np.prod(np.add(cell["principal_strain"], 1.)) == pytest.approx(np.linalg.det(b)/np.linalg.det(a))
    assert cell["initial_min_distance_angstrom"] == pytest.approx(2.35)
    assert rows[-1]["input_pin_checked"] and rows[-1]["completed_steps"] > 0
    seed = call(rows[-1]["inspect_request"])["value"]
    assert seed["initial_settings"] == partial["initial_settings"] | {"fmax_ev_per_angstrom": .186}
    dest = project / "review-preview"
    params = seed["application_plan"]["preview_parameters"]
    compiled = route(dict(server="vasp", tool="vasp_input_bundle_compile", arguments=dict(workdir=str(dest), **params)))
    assert compiled["status"] == "preview" and not dest.exists()
    assert compiled["structure_identity"]["planned_sha256"] == seed["structure_sha256"]
    assert not review["execution_performed"] and not review["submission_requested"]
    changed = call(dict(request, limits=dict(request["limits"], max_displacement_angstrom=.001)))
    assert changed["records"][-1]["reasons"] == ["large_nonaffine_displacement"]


def test_geometry_review_removes_affine_motion_and_periodic_images() -> None:
    from chem_compute_ml.mlp_fitting_data import MlpGeometry, geometry_key
    from chem_compute_ml.mlp_relaxation_seed import GeometryLimits, review_endpoint

    # Geometric control only: impose a known deformation and a lattice translation
    # on one site. The inherited partial forces do not qualify the altered frame.
    result = _fire(variable=True)
    start = result["initial_settings"]["geometry"]
    frame = result["frames"][0]
    transform = np.diag([1.12, 1., .95])
    cell = np.asarray(start["cell_angstrom"]) @ transform
    positions = np.asarray(start["positions_angstrom"]) @ transform
    positions[1] += cell[0] - cell[1]
    frame["geometry"].update(cell_angstrom=cell.tolist(), positions_angstrom=positions.tolist())
    frame["geometry_sha256"] = geometry_key(MlpGeometry.model_validate(frame["geometry"]).to_ase())
    limits = GeometryLimits(min_distance_angstrom=1., max_displacement_angstrom=.01, max_principal_strain=.1)
    checked = review_endpoint(result, limits, None)
    assert checked["principal_strain"] == pytest.approx([.12, 0., -.05])
    assert checked["max_nonaffine_displacement_angstrom"] < 1e-10
    assert "large_cell_strain" in checked["reasons"]
    assert "large_nonaffine_displacement" not in checked["reasons"]


def test_same_frame_force_review_never_needs_a_later_vasp_energy(workflow: tuple[Path, Invoke, Invoke, Invoke]) -> None:
    root, _, _, route = workflow
    work = root / "oxide-force"
    work.mkdir()
    (work / "POSCAR").write_text(
        "oxide\n1\n6 0 0\n0 6 0\n0 0 10\nMg O\n1 1\nSelective dynamics\nCartesian\n"
        "0 0 0 F F F\n0 0 2 F F T\n"
    )
    records = [
        "VRHFIN =Mg: s\n VRHFIN =O: p\n ions per type = 1 1\n"
        "direct lattice vectors     reciprocal lattice vectors\n"
        "6 0 0 .166 0 0\n0 6 0 0 .166 0\n0 0 10 0 0 .1\n"
    ]
    for step, z, force in [(1, 2., -.4), (2, 1.96, .02)]:
        records.append(
            f"Iteration {step}( 1)\n free energy TOTEN = -{step}.2 eV\n"
            " aborting loop because EDIFF is reached\n POSITION    TOTAL-FORCE\n ----\n"
            f" 0 0 0 4 0 0\n 0 0 {z} 0 0 {force}\n ----\n free energy TOTEN = -{step}.2 eV\n"
            " LOOP+: cpu time 1.0: real time 2.0\n"
        )
    (work / "OUTCAR").write_text("".join(records))
    health = route(dict(server="vasp", tool="vasp_diagnose_convergence",
                        arguments=dict(workdir=str(work), include_force_reference=True)))["trajectory_health"]
    first = health["first_force_reference"]
    assert "energy_ev" not in first and first["forces_ev_per_angstrom"][1][2] == -.4
    example = skill_example("chem-ml-real-compute-runbook", "mlip_compare_model_agreement", case="active_projection")
    row = example["arguments"]["aligned_frames"][0]
    state = dict(charge=0, magnetic_state="nonmagnetic")
    row.update(
        mask_basis="direct", atom_map=[1, 0], dft=dict(first, **state, converged=True, settings_hash="fixture"),
        ml=dict(
            **state, weight_ref="synthetic", force_basis="raw", active_mask=[[0, 0, 1], [0, 0, 0]],
            geometry=dict(first["geometry"], species=["O", "Mg"], positions_angstrom=[[0, 0, 2], [0, 0, 0]]),
            forces_ev_per_angstrom=[[0, 0, -.25], [3, 0, 0]], energy_ev=-2.1,
        ),
    )
    result = route(example)
    checked, = result["aligned"]["frames"]
    assert checked["status"] == "force_only" and checked["reason"] == "missing_finite_energy", checked
    assert not result["comparisons"] and result["aligned"]["excluded_groups"] == [row["comparison_group"]]
    all_atoms = checked["groups"]["all"]
    assert all_atoms["max_vector_error"] == 1
    assert all_atoms["active"]["max_vector_error"] == pytest.approx(.15)
    assert all_atoms["active"]["dft_net_normal"] == -.4
    row["ml"]["geometry"]["positions_angstrom"][0][2] = 1.96
    mismatched, = route(example)["aligned"]["frames"]
    assert mismatched["reason"] == "geometry_mismatch" and "groups" not in mismatched


def test_fire_force_review_matches_only_its_own_poscar(workflow: tuple[Path, Invoke, Invoke, Invoke]) -> None:
    project, _, _, route = workflow
    run: Callable[..., JsonDict] = _relax_registered_calculator
    make: Callable[..., Any] = LennardJones
    encode: Callable[..., bytes] = _receipt_bytes

    def call(request: JsonDict) -> JsonDict:
        return route(dict(server="ml-train", tool="mlp_read_receipt",
                          arguments=dict(project_root=str(project), request=request)))

    request = skill_example("chem-ml-real-compute-runbook", "mlp_read_receipt", case="review-seeds")["request"]
    request.update(samples=[], include_force_review=True)
    for name, z in (("A", 2.1), ("B", 2.6)):
        settings = RelaxationSettings.model_validate(dict(
            geometry=dict(
                species=["Na", "Cl", "F"]*2,
                positions_angstrom=[[0,0,0], [2.1,0,0], [0,2.2,0], [0,0,z], [2.1,0,z], [0,2.2,z]],
                cell_angstrom=np.diag([8.,8.,12.]).tolist(), pbc=[True]*3,
            ),
            electronic_state=dict(charge=0, multiplicity=1), fixed_indices=[0,1,2],
            steps=50, max_step_angstrom=.06, fmax_ev_per_angstrom=.05,
        ))
        result = run(
            SimpleNamespace(settings=settings), make(epsilon=.1, sigma=2., rc=3.9),
            digest("NaClF-test"), {}, {}, dict(device="cpu", load_seconds=0., resources={}),
            dict(min_distance_angstrom=1.),
            dict(applicability=dict(boundary="material", limitations=["magnetic_state_uncontrolled"])),
        )
        assert result["converged"] and result["completed_steps"] > 0
        for label, record in [(name, result), (name + "-bad", dict(result, force_unit="Ha/Bohr"))]:
            data = encode(record, operation="relax", request_sha256=digest(label))
            path = project / (label + ".json")
            path.write_bytes(data)
            request["samples"].append(dict(
                sample_id=label, receipt=dict(path=str(path), sha256=sha256(data).hexdigest()),
                expected_initial_structure_sha256=result["initial_structure_sha256"],
            ))
    a, bad_a, b, bad_b = call(request)["records"]
    assert bad_a["reasons"] == bad_b["reasons"] == ["endpoint_force_convention_conflict"]
    seeds = [call(row["inspect_request"])["value"] for row in (a, b)]
    assert seeds[0]["structure_sha256"] != seeds[1]["structure_sha256"]

    def diagnose(selected: JsonDict, name: str, error: float) -> JsonDict:
        work = project / name
        work.mkdir()
        (work / "POSCAR").write_text(selected["poscar_content"])
        # Recompute in POSCAR order, independently of the review map, then
        # perturb one fixed Cl and one mobile F by different amounts.
        atoms: Any = read(work / "POSCAR", format="vasp")
        atoms.calc = make(epsilon=.1, sigma=2., rc=3.9)
        forces = atoms.get_forces(apply_constraint=False)
        forces[2,1] += 2.
        forces[5,2] -= error
        lines = [" ".join(f"{x:.10f}" for x in row) for row in np.column_stack((atoms.positions, forces))]
        (work / "OUTCAR").write_text(
            "VRHFIN =Na: s\n VRHFIN =Cl: s\n VRHFIN =F: s\n ions per type = 2 2 2\n"
            "direct lattice vectors     reciprocal lattice vectors\n"
            "8 0 0 .125 0 0\n0 8 0 0 .125 0\n0 0 12 0 0 .083\n"
            "Iteration 1( 1)\n free energy TOTEN = -3.2 eV\n"
            " aborting loop because EDIFF is reached\n POSITION    TOTAL-FORCE\n ----\n "
            + "\n ".join(lines) + "\n ----\n free energy TOTEN = -3.2 eV\n LOOP+: cpu time 1.0: real time 2.0\n"
        )
        return route(dict(server="vasp", tool="vasp_diagnose_convergence",
                            arguments=dict(workdir=str(work), include_force_reference=True)))

    def pin(data: JsonDict, name: str) -> JsonDict:
        path = project / (name + "-diagnosis.json")
        path.write_text(json.dumps(data))
        return dict(path=str(path), sha256=sha256(path.read_bytes()).hexdigest())

    first = diagnose(seeds[0], "salt-a", .25)
    selected = seeds[1]
    second = diagnose(selected, "salt", .125)
    health = second["trajectory_health"]
    bad = deepcopy(health)
    bad["first_force_reference"]["force_unit"] = "Ha/Bohr"
    left, right = request["samples"][::2]
    left.update(first_force_receipt=pin(first, "first"))
    right.update(first_force_receipt=pin(health, "second"))
    summary = call(dict(request, samples=[
        left, right, dict(right, sample_id="copy"),
        dict(left, sample_id="swapped", first_force_receipt=right["first_force_receipt"]),
        dict(right, sample_id="mixed", first_force_receipt=pin(bad, "mixed")),
        dict(right, sample_id="stale", first_force_receipt=dict(right["first_force_receipt"], sha256="0"*64)),
    ]))
    assert summary["status"] == "partial", str(summary)[:600]
    one, two, copy, swapped, mixed, stale = [item["first_force_review"] for item in summary["records"]]
    for report, expected, seed in zip([one, two], [.25, .125], seeds, strict=True):
        assert report["status"] == "geometry_only" and report["unit"] == "eV/angstrom", report
        assert report["atom_map"] == [0,3,1,4,2,5] and report["structure_sha256"] == seed["structure_sha256"]
        assert report["raw"]["max_vector_error"] == pytest.approx(2.)
        assert report["active"]["max_vector_error"] == pytest.approx(expected)
        assert report["active"]["component_rmse"] == pytest.approx(expected / np.sqrt(18))
    assert copy["same_reference_as"] == "B"
    assert swapped["reason"] == "geometry_mismatch"
    assert mixed["reason"] == "force_unit_conflict"
    assert stale["reason"] == "mlp_source_digest_mismatch"
    example = skill_example("chem-ml-real-compute-runbook", "mlip_compare_model_agreement", case="active_projection")
    row = example["arguments"]["aligned_frames"][0]
    row.update(dft=dict(health["first_force_reference"], charge=0, magnetic_state="nonmagnetic",
                        converged=True, settings_hash="fixture"), **selected["force_review"])
    assert row["atom_map"] == [0,3,1,4,2,5] and "energy_ev" not in row["ml"]
    reply = route(example)
    check, = reply["aligned"]["frames"]
    assert check["reason"] == "unverified_magnetic_state" and not reply["comparisons"], check
    assert check["groups"]["all"]["max_vector_error"] == pytest.approx(2.)
    assert check["groups"]["all"]["active"]["max_vector_error"] == pytest.approx(.125)
    row.update(**seeds[0]["force_review"])
    wrong, = route(example)["aligned"]["frames"]
    assert wrong["reason"] == "geometry_mismatch" and "groups" not in wrong


def test_holdout_peak_to_static_preview(workflow: tuple[Path, Invoke, Invoke, Invoke]) -> None:
    from packages.chem_compute_ml.tests.test_mlp_prediction_report_mcp import _labels, _score

    project, _, _, route = workflow

    def ml(request: JsonDict) -> JsonDict:
        args = dict(project_root=str(project), request=request)
        if request["operation"] != "inspect":
            args["output_dir"] = str(project)
        return route(dict(server="ml-train", tool="ml_train_mlp" if "output_dir" in args else "mlp_read_receipt",
                          arguments=args))

    labels = _labels()
    frame = labels[-1]
    # The synthetic LJ interaction here is species-independent. Exercise both
    # a noncontiguous species block and a separate ordering of force rows.
    frame["geometry"]["species"] = ["Ar", "Ne", "Ar"]
    frame.update(label_to_geometry=[2, 0, 1], force_species=["Ar", "Ar", "Ne"],
                 forces=np.array(frame["forces"])[[2, 0, 1]].tolist())
    dataset = ml(dict(operation="revise_dataset", frames=dict(inline=labels)))
    assert "receipt" in dataset, str(dataset)[:400]
    base = dict(operation="inspect", receipt=dataset["receipt"], dataset_split="test")
    blind = ml(dict(base, section="dataset_prediction_extxyz"))["value"]
    path = project / "lj-review.extxyz"
    pin = _score(path, blind["extxyz"], .1, "MACE")
    images = read(path, index=":")
    assert isinstance(images, list)
    next(image for image in images if len(image) == 3).arrays["MACE_forces"][1, 2] += 3.
    write(path, images, format="extxyz")
    pin["sha256"] = sha256(path.read_bytes()).hexdigest()
    summary = ml(dict(base, section="dataset_prediction_summary", predictions=[pin]))["value"]
    report = summary["reports"]["predictions"]
    peak = report["largest_absolute_errors"]["max_force_vector_error_ev_per_angstrom"]
    assert peak["frame_id"] == frame["frame_id"]
    preview = dict(task_family="static", periodic_boundary_flags=[True]*3, kpoints=[1]*3)
    query = dict(report["geometry_request"], section="dataset_prediction_extxyz", seed_preview=preview)
    response = ml(query)
    assert "value" in response, str(response)[:400]
    page = response["value"]
    assert not page["labels_included"] and "REF_" not in page["extxyz"]
    row = next(r for r in page["items"] if r["label_sha256"] == peak["label_sha256"])
    seed = row["structure_review"]
    assert row["split"] == "test" and not seed["submission_requested"] and not seed["constraints_available"]
    assert seed["origin"]["source_sha256"] == frame["source"]["source_sha256"]
    atom = peak["peak_atom"]
    mapping = seed["atom_mapping"]
    index = mapping["source_to_output"][atom["geometry_atom_index"]]
    assert index == 2 and mapping["output_to_stored_force"][index] == atom["stored_force_index"]
    opts = seed["application_plan"]["preview_parameters"]

    ordered = read(StringIO(opts["poscar_content"]), format="vasp")
    assert isinstance(ordered, Atoms) and ordered[index].symbol == atom["element"]
    np.testing.assert_allclose(ordered.positions[index], atom["position_angstrom"], atol=1e-10)
    destination = project / "holdout-preview"
    compiled = route(dict(server="vasp", tool="vasp_input_bundle_compile",
                          arguments=dict(workdir=str(destination), **opts)))
    assert compiled["status"] == "preview" and not destination.exists(), str(compiled)[:400]
    assert compiled["structure_identity"]["planned_sha256"] == seed["structure_sha256"]
    assert ml(dict(query, dataset_split="validation"))["status"] == "blocked"
    assert ml(dict(query, seed_preview=dict(preview, task_family="relax")))["status"] == "blocked"
