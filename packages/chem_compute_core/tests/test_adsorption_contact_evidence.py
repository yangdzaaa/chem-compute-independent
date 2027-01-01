from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms
from ase.io import write
from test_modeling_offline_handoffs import _example, _router

PREFLIGHT = "structure_adsorption_preflight"
BATCH = "structure_adsorption_batch_preflight"


def _surface(kind="OCO"):
    xyz = [[3, 3, 4], [5.4, 3, 4], [2, 6, 2]]
    xyz += [[4.2, 3, 5.8]] if kind == "O" else [[3, 3, 5.8], [4.2, 3, 6.35], [5.4, 3, 5.8]]
    atoms = Atoms("Cu3" + kind, positions=xyz, cell=[[14, 0, 0], [1, 14, 0], [2, 0, 24]], pbc=True)
    atoms.set_constraint(FixAtoms([2]))
    return atoms


def _save(root, name, atoms):
    path = root / name
    write(path, atoms, format="vasp", direct=True)
    return str(path)


def _args(root, kind):
    atoms = _surface(kind)
    src = _save(root, "POSCAR." + kind, atoms)
    args = _example(PREFLIGHT, "two_anchors", root)
    args["reference"]["path"] = src
    if kind == "O":
        args.update(adsorbate_indices=[3], adsorbate_bond_pairs=[])
        args["reference"]["target_indices"] = list(range(4))
        args["adsorption"]["required_contacts"] = [[3, 0], [3, 1]]
    args["structure_path"] = src
    return args, atoms


def test_reference_cannot_bless_a_missing_or_extra_binding_edge(tmp_path):
    with _router(tmp_path) as run:
        for kind in ("OCO", "NCO", "O"):
            args, atoms = _args(tmp_path, kind)
            r = run(PREFLIGHT, args)
            assert r["status"] == "ok", r.get("review_reasons")
            [contact] = r["adsorption"]["fragment_contacts"]
            assert contact["coordination"] == 2 and contact["denticity"] == (
                1 if kind == "O" else 2
            )
            assert r["endpoint_identity"]["retain_original_label"] is True
            moved = atoms.copy()
            moved.positions[3:] += atoms.cell[2] - atoms.cell[0]
            path = _save(tmp_path, "CONTCAR.cell", moved)
            equiv = run(PREFLIGHT, dict(args, structure_path=path))
            assert equiv["adsorption"]["contacts"] == r["adsorption"]["contacts"]
            assert equiv["reference_comparison"]["height_change_A"] == pytest.approx(0, abs=1e-10)
            assert equiv["endpoint_identity"]["retain_original_label"] is True
            assert equiv["vertical_layout"]["status"] == "review"
            policy = args["adsorption"]
            extra = run(PREFLIGHT, dict(args, adsorption=dict(policy, required_contacts=[[3, 0]])))
            assert extra["status"] == "review"
            assert extra["adsorption"]["unexpected_contacts"] == [policy["required_contacts"][1]]
            assert extra["reference_comparison"]["retain_original_label"] is False
            assert "initial_unexpected_contacts" in extra["endpoint_identity"]["events"]
            for i, contact_pair in enumerate(policy["required_contacts"]):
                changed = atoms.copy()
                if kind == "O":
                    changed.positions[3, 0] = atoms.positions[1 - i, 0]
                else:
                    changed.positions[contact_pair[0], 2] += 0.8
                path = _save(tmp_path, "CONTCAR.lost", changed)
                # Even a reference that already lost the contact can't qualify the state.
                for reference in (args["reference"], dict(args["reference"], path=path)):
                    row = run(PREFLIGHT, dict(args, structure_path=path, reference=reference))
                    assert row["adsorption"]["lost_contacts"] == [contact_pair]
                    assert row["status"] == "review"
                    assert row["endpoint_identity"]["retain_original_label"] is False
                    assert (
                        row["endpoint_identity"]["original_species_status"]
                        == "declared_checks_passed"
                    )
                    assert "final_lost_contacts" in row["endpoint_identity"]["events"]


def test_each_coadsorbate_needs_a_contact_and_a_valid_partition(tmp_path):
    args, atoms = _args(tmp_path, "OCO")
    del atoms[4]
    args.update(adsorbate_indices=[3, 4], adsorbate_bond_pairs=[])
    policy = args["adsorption"]
    policy.pop("required_contacts")
    policy.update(fragments=[[3], [4]])
    reference = _save(tmp_path, "POSCAR.O.O", atoms)
    args.update(
        structure_path=reference, reference=dict(path=reference, target_indices=list(range(5)))
    )
    with _router(tmp_path) as run:
        full = run(PREFLIGHT, args)
        assert full["status"] == "ok" and full["adsorption"]["uncontacted_fragments"] == []
        assert full["adsorption"]["coverage_per_A2"] == pytest.approx(2 / 196)
        atoms.positions[4, 2] = 8.5
        moved = _save(tmp_path, "CONTCAR.O.O", atoms)
        args.update(structure_path=moved)
        for path in (reference, moved, None):
            if path:
                args["reference"]["path"] = path
            else:
                args.pop("reference")
            row = run(PREFLIGHT, args)
            assert row["status"] == "review" and row["adsorption"]["uncontacted_fragments"] == [[4]]
            assert "adsorption_uncontacted_fragments" in row["review_reasons"]
            if path:
                assert row["endpoint_identity"]["retain_original_label"] is False
        policy.pop("fragments")
        policy.update(molecule_count=2)
        args.update(reference=dict(path=moved, target_indices=list(range(5))))
        missing = run(PREFLIGHT, args)
        assert missing["status"] == "review"
        assert missing["endpoint_identity"]["retain_original_label"] is None
        assert missing["adsorption"]["fragment_contacts"] == []
        assert "adsorption_fragment_partition_missing" in missing["review_reasons"]
        policy.update(molecule_count=200)
        bad = run(PREFLIGHT, args)
        assert bad["status"] == "invalid"
        assert "adsorption_metrics_invalid:inconsistent_molecule_count" in bad["problems"]


def test_pair_specific_windows_and_unknowns(tmp_path):
    args, _ = _args(tmp_path, "NCO")
    policy = args["adsorption"]
    with _router(tmp_path) as run:
        for update in (
            dict(required_contacts=[[3, False]]),
            dict(required_contacts=[[3, 0], [3, 0]]),
            dict(pair_ranges={"3-0": [0.4, 1]}),
            dict(pair_ranges={"0-3": [False, 1]}),
        ):
            assert (
                run(PREFLIGHT, dict(args, adsorption={**policy, **update}))["status"] == "invalid"
            )
        row = run(PREFLIGHT, dict(args, adsorption=dict(policy, pair_ranges={"0-3": [0.6, 0.8]})))
        assert row["adsorption"]["lost_contacts"] == [[3, 0]]
        missing = {k: v for k, v in policy["ranges"].items() if k != "Cu-N"}
        r = run(PREFLIGHT, dict(args, adsorption=dict(policy, ranges=missing)))
        assert r["adsorption"]["unresolved_contacts"] == [[3, 0]]
        assert r["adsorption"]["lost_contacts"] == []
        assert r["endpoint_identity"]["retain_original_label"] is None
        assert r["status"] == "review"


def test_parent_classification_requires_identity_and_never_includes_parent_ids(tmp_path):
    args = _example(BATCH, "parent_evidence", tmp_path)
    review = args["parent_review"]
    with _router(tmp_path) as run:
        result = run(BATCH, args)
        assert result["status"] == "review"
        assert result["parent_review"]["eligible_for_child_checks"] == ["next-p"]
        assert [r["task_id"] for r in result["parent_review"]["review_children"]] == ["next-q"]
        parent = review["parents"][0]
        for state in ("changed", "not_evaluated", None):
            parent.update(original_species_status=state, retain_original_label=True)
            assert not run(BATCH, args)["parent_review"]["eligible_for_child_checks"]
        parent["original_species_status"] = "declared_checks_passed"
        assert run(BATCH, args)["parent_review"]["eligible_for_child_checks"] == ["next-p"]
        review["parents"][0].pop("identity_valid")
        review["parents"][0]["donor_radius_ratios"] = [99]
        held = run(BATCH, args)
        assert not held["parent_review"]["eligible_for_child_checks"]
        review["cases"][0]["task_id"] = "q"
        assert run(BATCH, args)["status"] == "invalid"
        review["cases"][0]["task_id"] = " "
        assert run(BATCH, args)["status"] == "invalid"
        review["cases"][0]["task_id"] = "unknown"
        review["cases"][1]["parent_task_id"] = "unknown"
        assert run(BATCH, args)["status"] == "invalid"


def test_uniform_motion_and_changed_slab_edges_have_distinct_diagnostics(tmp_path):
    args, atoms = _args(tmp_path, "NCO")
    atoms.set_constraint()
    args["fixed_layer_indices"] = []
    args["reference"]["path"] = _save(tmp_path, "POSCAR.free", atoms)
    with _router(tmp_path) as run:
        atoms.positions += [0.5, 0, 0]
        p = _save(tmp_path, "CONTCAR.drift", atoms)
        r = run(PREFLIGHT, dict(args, structure_path=p))["reference_comparison"]
        np.testing.assert_allclose(r["substrate_drift_A"], [0.5, 0, 0], atol=1e-9)
        assert r["substrate_rmsd_A"] < 1e-9 and not r["events"]
        atoms.positions[1, 0] += 1.4
        p = _save(tmp_path, "CONTCAR.rebuilt", atoms)
        r = run(PREFLIGHT, dict(args, structure_path=p))
        assert "possible_reconstruction" in r["endpoint_identity"]["events"]
        assert r["reference_comparison"]["substrate_rmsd_A"] > 0.2
        assert r["reference_comparison"]["retain_original_label"] is False
        assert Path(p).is_file()


def test_fitted_endpoints_require_real_candidate_ids(tmp_path):
    args, atoms = _args(tmp_path, "NCO")
    args["structure_paths"] = [args.pop("structure_path")]
    args["adsorption"]["symprec_A"] = 1e-4
    coords = atoms.positions[3:].tolist()
    with _router(tmp_path) as run:
        for bad in (None, True, " "):
            req = dict(args, fit_recheck=[dict(candidate_id=bad, rigid_A=coords, fitted_A=coords)])
            r = run(BATCH, req)
            assert r["status"] == "invalid" and r["results"][0]["status"] == "ok"
            assert r["problems"] == ["fit_recheck_requires_unique_candidates"]
        for bad in (True, "6.8", None):
            fitted = [[bad, 3, 6.8], *coords[1:]]
            req = dict(args, fit_recheck=[dict(candidate_id="x", rigid_A=coords, fitted_A=fitted)])
            r = run(BATCH, req)
            assert r["status"] == "invalid" and r["results"][0]["status"] == "ok"
            assert r["problems"] == ["fit_coordinates_must_match_ordered_adsorbate_indices"]
            assert "fit_recheck" not in r


def test_initial_clash_outside_required_bridge_cannot_qualify_relaxed_pose(tmp_path):
    args, atoms = _args(tmp_path, "O")
    # Third surface Cu starts too close to O. Moving it away changes neither
    # required bridge edge nor the substrate graph.
    atoms.append("Cu")
    atoms.positions[4] = [4.2, 2, 5.8]
    args["slab_indices"].append(4)
    args["reference"].update(
        path=_save(tmp_path, "POSCAR.clash", atoms), target_indices=list(range(5))
    )
    atoms.positions[4] = [4.2, 0.5, 4]
    args["structure_path"] = _save(tmp_path, "CONTCAR.relaxed", atoms)
    with _router(tmp_path) as run:
        row = run(PREFLIGHT, args)
    comparison = row["reference_comparison"]
    assert [e["atoms"] for e in comparison["initial"]["short"]] == [[3, 4]]
    assert comparison["initial"]["contacts"] == comparison["final"]["contacts"] == [[3, 0], [3, 1]]
    assert comparison["initial"]["substrate_edges"] == comparison["final"]["substrate_edges"]
    assert not row["adsorption"]["short"]
    assert row["status"] == "review"
    assert row["endpoint_identity"]["events"] == ["initial_short"]
    assert row["endpoint_identity"]["retain_original_label"] is False
    assert row["endpoint_identity"]["original_species_status"] == "declared_checks_passed"
    assert comparison["retain_original_label"] is False


def test_half_cell_drift_separates_layer_motion_from_reconstruction(tmp_path):
    args, atoms = _args(tmp_path, "NCO")
    atoms.set_constraint()
    args["fixed_layer_indices"] = []
    args["adsorption"]["layers"] = [[2], [0, 1]]
    full = dict(path=_save(tmp_path, "full", atoms), target_indices=list(range(6)))
    clean = dict(path=_save(tmp_path, "clean", atoms[[2, 0, 1]]),
                 target_indices=[2, 0, 1], clean_slab=True)
    # A tiny differential displacement straddles the MIC cut at ±7 Å.
    atoms.positions += [7, 0, 0]
    atoms.positions[0, 0] -= 0.001
    atoms.positions[1, 0] += 0.001
    atoms.positions[1] -= atoms.cell[0]
    atoms.positions[3:] += atoms.cell[1]
    with _router(tmp_path) as run:
        path = _save(tmp_path, "drift", atoms)
        for reference in (full, clean):
            row = run(PREFLIGHT, dict(args, structure_path=path, reference=reference))
            review = row["reference_comparison"]
            assert review["substrate_rmsd_A"] == pytest.approx(0.001 * np.sqrt(2 / 3))
            assert abs(review["substrate_drift_A"][0]) == pytest.approx(7)
            assert review["layer_rmsd_A"] == pytest.approx([0, 0.001], abs=1e-10)
            assert not review["events"]
            if reference is full:
                assert review["site_migration_A"] < 1e-10
                assert review["adsorbate_rmsd_A"] < 1e-10
        atoms.positions[1, 0] += 1.4
        path = _save(tmp_path, "rebuilt", atoms)
        row = run(PREFLIGHT, dict(args, structure_path=path, reference=clean))
        review = row["reference_comparison"]
        assert review["events"] == [{"changes": ["possible_reconstruction"]}]
        assert review["substrate_rmsd_A"] > 0.2


def test_substrate_site_permutation_is_not_unique_reconstruction_evidence(tmp_path):
    args, atoms = _args(tmp_path, "NCO")
    args["adsorption"].update(layers=[[2], [0, 1]], stable_indices=[2])
    clean = dict(path=_save(tmp_path, "clean", atoms[[2, 0, 1]]), clean_slab=True)
    atoms.positions[0] += atoms.cell[0]
    args["structure_path"] = _save(tmp_path, "wrapped", atoms)
    with _router(tmp_path) as run:
        def check(reference):
            row = run(PREFLIGHT, dict(args, reference=reference))
            assert row["status"] == "review" and "reference_comparison" not in row
            assert "substrate_mapping_or_exchange_unresolved" in row["review_reasons"]
            assert row["adsorption"]["contacts"] == [[3, 0], [5, 1]]
            review = row["reference_mapping_review"]
            assert review["status"] == "ambiguous" and review["index_base"] == 0
            assert review["under_declared_mapping"]["retain_original_label"] is None
            return row, review

        _, mismatch = check(dict(clean, target_indices=[0, 1, 2]))
        assert [s["coincident_target"] for s in mismatch["alternate_slab_sites"]] == [2, 0, 1]
        assert mismatch["under_declared_mapping"]["events"] == [{"changes": ["possible_reconstruction"]}]
        proper = run(PREFLIGHT, dict(args, reference=dict(clean, target_indices=[2, 0, 1])))
        assert proper["reference_comparison"]["layer_rmsd_A"] == pytest.approx([0, 0], abs=1e-10)
        # The same observations could come from actual exchange. Never silently undo it.
        atoms.positions[[0, 1]] = atoms.positions[[1, 0]]
        args["structure_path"] = _save(tmp_path, "exchanged", atoms)
        args["adsorption"]["required_contacts"] = [[3, 1], [5, 0]]
        row = run(PREFLIGHT, args)
        assert row["endpoint_identity"]["retain_original_label"] is None
        conditional = row["reference_mapping_review"]["under_declared_mapping"]
        assert conditional["layer_rmsd_A"] == pytest.approx([0, 2.4], abs=1e-10)
        assert "site_migration" in conditional["events"][0]["changes"]
