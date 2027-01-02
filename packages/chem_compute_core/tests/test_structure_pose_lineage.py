"""Independent synthetic surface poses and force decompositions."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixCartesian
from ase.io import write
from chem_compute_ml.adsorption import equivalence, fit_recheck, force_metrics
from test_adsorption_contact_evidence import _args, _save
from test_modeling_offline_handoffs import Snapshot, _cu_surface, _example, _router
from test_structure_endpoint_mapping import _inputs
from test_structure_molecular_handoff import BUILD, _oh

BATCH = "structure_adsorption_batch_preflight"


def test_fit_groups_verify_source_order_and_count_both_merges_and_splits(tmp_path):
    _inputs(tmp_path)
    (tmp_path / "trajectory.sdf").write_text(_oh() + _oh(15))
    with _router(tmp_path) as run:
        generated = run(BUILD, _example(BUILD, "selected_oh", tmp_path))
        args = _example(BATCH, "fit_split_merge", tmp_path)
        path = Path(generated["candidates"][0]["path"])
        assert path.name == Path(args["structure_paths"][0]).name
        args["structure_paths"] = [str(path)]
        report = run(BATCH, args)["fit_recheck"]
        assert report["rigid_groups"] == [["a", "c"], ["b"]]
        assert report["fitted_groups"] == [["a", "b"], ["c"]]
        assert report["retain_split_groups"] == [["a", "c"]]
        assert report["merged_fitted_groups"] == [["a", "b"]]
        assert report["distinct_rigid_pairs"] == 2 and report["merged_pairs"] == 1
        assert report["merged_pair_fraction"] == 0.5
        assert report["rigid_duplicate_fraction"] == report["fitted_duplicate_fraction"] == 1 / 3
        assert report["source_atom_indices"] == [0, 1]
        assert report["adsorbate_symbols"] == ["H", "O"]
        assert report["source_poscar_sha256"] == sha256(path.read_bytes()).hexdigest()
        assert report["checked_declaration_counts"]["record_sha256"] == 0
        for item in args["fit_recheck"]:
            for field in ("source_poscar_sha256", "record_sha256"):
                item[field] = report[field]
        for field, bad in [
            ("adsorbate_indices", [3, 4]),
            ("adsorbate_symbols", ["O", "H"]),
            ("source_atom_indices", [False, True]),
            ("source_atom_indices", [1, 0]),
            ("record_sha256", "0" * 64),
            ("source_poscar_sha256", "0" * 64),
        ]:
            changed = deepcopy(args)
            changed["fit_recheck"][-1][field] = bad
            failed = run(BATCH, changed)
            assert failed["status"] == "invalid" and "fit_recheck" not in failed
            assert failed["problems"] == ["fit_template_mismatch:" + field]
            assert failed["results"][0]["status"] == "ok"
        recovered = run(BATCH, args)["fit_recheck"]
        assert set(recovered["checked_declaration_counts"].values()) == {3}
        assert recovered["fitted_groups"] == report["fitted_groups"]
        for flag in ("proper_rotations_only", "preserve_adsorbate_order"):
            failed = run(BATCH, dict(args, adsorption={**args["adsorption"], flag: "false"}))
            assert failed["status"] == "invalid" and "fit_recheck" not in failed
            assert f"boolean_{flag}_required" in failed["problems"]


def test_fit_split_replay_binds_both_stages_by_id_not_batch_position(tmp_path):
    args, atoms = _args(tmp_path, "OCO")
    args["structure_paths"] = [args.pop("structure_path")]
    args["adsorption"]["symprec_A"] = 0.01
    x = atoms.positions[3:]
    args["fit_recheck"] = [
        dict(candidate_id="west", rigid_A=x.tolist(), fitted_A=x.tolist()),
        dict(
            candidate_id="east",
            rigid_A=(x + atoms.cell[0]).tolist(),
            fitted_A=(x + 0.3).tolist(),
            rigid_origin="original",
            fitted_origin="reconstructed",
        ),
        dict(candidate_id="high", rigid_A=(x + 0.8).tolist(), fitted_A=(x + 0.8).tolist()),
    ]
    with _router(tmp_path) as run:
        report = run(BATCH, args)["fit_recheck"]
        assert report["retain_split_groups"] == [["west", "east"]]
        west, east, high = report["candidate_bindings"]
        assert west["rigid_origin"] == "unspecified"
        assert east["rigid_origin"] == "original" and east["fitted_origin"] == "reconstructed"
        changed = deepcopy(args)
        changed["fit_recheck"][1]["fitted_A"][0][1] += 0.2
        updated = run(BATCH, changed)["fit_recheck"]
        assert report["fitted_groups"] == updated["fitted_groups"]
        other = updated["candidate_bindings"][1]
        assert east["rigid_binding_sha256"] == other["rigid_binding_sha256"]
        assert east["fitted_binding_sha256"] != other["fitted_binding_sha256"]

        for row, pin in zip(args["fit_recheck"], report["candidate_bindings"], strict=True):
            row.update(pin)
        args["fit_recheck"].reverse()
        replay = run(BATCH, args)["fit_recheck"]
        assert replay["candidate_bindings"] == [high, east, west]
        assert replay["retain_split_groups"] == [["east", "west"]]
        for key, value, stage in [
            ("fitted_A", changed["fit_recheck"][1]["fitted_A"], "fitted"),
            ("rigid_A", x.tolist(), "rigid"),  # symmetry-equivalent, different starting image
            ("fitted_origin", "original", "fitted"),
            ("rigid_binding_sha256", west["rigid_binding_sha256"], "rigid"),
        ]:
            bad = deepcopy(args)
            bad["fit_recheck"][1][key] = value
            failed = run(BATCH, bad)
            assert failed["status"] == "invalid" and "fit_recheck" not in failed
            assert failed["problems"] == [f"fit_candidate_mismatch:east:{stage}"]


def test_adsorption_declared_bond_events_survive_an_unrelated_pair_gap(tmp_path):
    start = Atoms(
        "CuNOHHH",
        positions=[[4, 4, 4], [4, 4, 6], [5.4, 4, 6], [3.1, 4, 6], [4, 3, 6], [5.4, 5, 6]],
        cell=[14, 14, 25],
        pbc=True,
    )
    end = start.copy()
    end.positions[[2, 5], 0] += 1.5
    ref, dest = tmp_path / "POSCAR", tmp_path / "CONTCAR"
    write(ref, start, format="vasp")
    write(dest, end, format="vasp")
    policy = {
        "ranges": {
            "N-O": [0.7, 1.25],
            "H-N": [0.7, 1.2],
            "H-O": [0.7, 1.2],
            "Cu-N": [0.7, 1.2],
            "Cu-O": [0.7, 1.2],
            "Cu-H": [0.7, 1.2],
        }
    }
    args = dict(
        structure_path=str(dest),
        adsorbate_indices=list(range(1, 6)),
        slab_indices=[0],
        reference=dict(path=str(ref), target_indices=list(range(6))),
        adsorption=policy,
    )
    with _router(tmp_path) as run:
        check = "structure_adsorption_preflight"
        uncertain = run(check, dict(args, structure_path=str(ref)))["endpoint_identity"]
        assert uncertain["original_species_status"] == "not_evaluated"
        assert uncertain["retain_original_label"] is None
        assert uncertain["mapped_components"] == {"initial": None, "final": None}
        for before, after, change in [(ref, dest, "broken"), (dest, ref, "formed")]:
            params = dict(
                args, structure_path=str(after), reference=dict(args["reference"], path=str(before))
            )
            result = run(check, params)
            identity = result["endpoint_identity"]
            assert identity["original_species_status"] == "changed"
            assert identity["retain_original_label"] is False
            assert {
                "declared_bond_change",
                "bond_evidence_gap",
                "chemical_bond_changed:2:3",
            } <= set(identity["events"])
            assert "dissociation" not in identity["events"]
            assert result["reference_comparison"]["events"][0][change] == [[1, 2]]
        policy["ranges"]["H-H"] = [0.7, 1.2]
        confirmed = run(check, args)
        assert "dissociation" in confirmed["endpoint_identity"]["events"]
        assert confirmed["status"] == "review" and dest.is_file()
        assert confirmed["endpoint_identity"]["mapped_components"]["final"] == [
            {"target_indices": [1, 3, 4], "element_counts": {"N": 1, "H": 2}},
            {"target_indices": [2, 5], "element_counts": {"O": 1, "H": 1}},
        ]
        transferred = end.copy()
        transferred.positions[4] = [6.9, 3, 6]
        write(dest, transferred, format="vasp")
        identity = run(check, args)["endpoint_identity"]
        assert identity["retain_original_label"] is False
        assert {"possible_proton_transfer", "hydrogen_owner_changed:5"} <= set(identity["events"])
        assert identity["mapped_components"]["final"][1] == {
            "target_indices": [2, 4, 5],
            "element_counts": {"O": 1, "H": 2},
        }
        switched = start.copy()
        switched.positions[1:, 0] -= 1.4
        write(dest, switched, format="vasp")
        identity = run(check, args)["endpoint_identity"]
        assert "anchor_switch" in identity["events"] and "dissociation" not in identity["events"]
        assert identity["retain_original_label"] is False
        assert identity["mapped_components"]["initial"] == identity["mapped_components"]["final"]
        write(dest, start[:-1], format="vasp")
        failed = run(check, dict(args, adsorbate_indices=[1, 2, 3, 4]))
        assert failed["status"] == "invalid" and "endpoint_identity" not in failed
        assert failed["reference_composition_delta"] == {"H": -1}
        write(dest, start, format="vasp")
        assert run(check, args)["endpoint_identity"]["retain_original_label"]


def test_order_and_mirror_branches_are_optional_and_preserve_skew_cell_images():
    a = Atoms(
        "CuOOC",
        positions=[[0, 0, 0], [1, 2, 2], [2, 3, 2.4], [1, 3, 3]],
        cell=[10, 10, 20],
        pbc=True,
    )
    mirror = a.copy()
    mirror.positions[:, 0] *= -1
    reordered = a[[0, 2, 1, 3]]
    policy = dict(adsorbate_indices=[1, 2, 3], symprec_A=1e-5)
    assert equivalence([a, mirror, reordered], policy)["groups"] == [[0, 1, 2]]
    strict = dict(policy, preserve_adsorbate_order=True, proper_rotations_only=True)
    assert equivalence([a, mirror, reordered], strict)["groups"] == [[0], [1], [2]]
    a.set_cell([[10, 0, 0], [8, 6, 0], [2, 2, 20]])
    x = a.positions[1:]
    y = x + np.stack([a.cell[0], -a.cell[1], a.cell[0] - a.cell[1]])
    y[0, 1] += 9e-6
    samples = [
        dict(candidate_id=0, rigid_A=x, fitted_A=x),
        dict(candidate_id=1, rigid_A=y, fitted_A=y),
    ]
    result = fit_recheck(a, strict, samples)
    assert result["merged_pair_fraction"] is None
    assert result["fitted_groups"] == [[0, 1]]
    y[0, 1] += 2e-6
    assert fit_recheck(a, strict, samples)["fitted_groups"] == [[0], [1]]
    y[1] = y[0] + a.cell[0]
    with pytest.raises(ValueError, match="coincident_adsorbate_atoms"):
        fit_recheck(a, strict, samples)


@pytest.mark.parametrize("offset", [0, 1_000_000])
def test_mass_weighted_force_partition_is_origin_independent(offset):
    a = Atoms(
        "CuCO",
        positions=[[0, 0, 0], [offset + 0.2, 2, 4], [offset + 9.0, 2, 4]],
        cell=[10, 10, 20],
        pbc=True,
    )
    p = dict(adsorbate_indices=[1, 2], limits=dict(torque_eV=0.2, internal=0.1))
    translation = a.get_masses()[1:, None] * np.ones((2, 3))
    for component, forces, advice in [
        ("translation", translation, []),
        ("rotation", [[0, 0, 1], [0, 0, -1]], ["resample_orientation"]),
        ("internal", [[1, 0, 0], [-1, 0, 0]], ["review_conformer_and_bonds"]),
    ]:
        result = force_metrics(a, p, [[0, 0, 0], *forces])
        raw = result["raw"]
        np.testing.assert_allclose(raw[component], forces, rtol=0, atol=1e-12)
        assert (
            max(raw[k] for k in ("residual_force", "residual_torque", "reconstruction_max")) < 1e-12
        )
        assert [item["action"] for item in result["advice"]] == advice
        if component == "rotation":
            assert raw["torque_eV"] == pytest.approx([0, -1.2, 0])
    single = force_metrics(a, dict(adsorbate_indices=[1]), np.ones((3, 3)))["raw"]
    assert single["internal_max"] < 1e-12
    a.set_masses([63, 0, 16])
    with pytest.raises(ValueError, match="positive_finite_adsorbate_masses_required"):
        force_metrics(a, p, np.ones((3, 3)))


@pytest.mark.parametrize("bend", [0.0, 2e-7, 1e-5, 0.35])
def test_nearly_linear_rotation_does_not_trigger_internal_force_advice(bend):
    a = Atoms(
        "CuOCO",
        positions=[[0, 0, 0], [1, 1, 3], [2, 2, 4 + bend], [3, 3, 5]],
        cell=[10, 10, 20],
        pbc=True,
    )
    policy = dict(adsorbate_indices=[1, 2, 3], limits=dict(internal=1e-4))
    masses = a.get_masses()[1:]
    center = np.average(a.positions[1:], axis=0, weights=masses)
    # Rotate about y with a translation along y. Blocking y leaves only the
    # rotation. Coefficients give forces in eV/Å with masses in u.
    rigid = masses[:, None] * np.cross([0, .02, 0], a.positions[1:] - center)
    drift = masses[:, None] * np.array([0, -.02, 0])
    a.set_constraint(FixCartesian([1, 2, 3], mask=[False, True, False]))
    result = force_metrics(a, policy, [[0, 0, 0], *(rigid + drift)])
    assert result["advice"] == []
    for key in ("raw", "active"):
        split = result[key]
        np.testing.assert_allclose(split["rotation"], rigid, atol=1e-12, rtol=0)
        np.testing.assert_allclose(split["translation"], drift if key == "raw" else 0,
                                   atol=1e-12, rtol=0)
        assert max(split["internal_max"], split["residual_torque"], split["residual_force"]) < 1e-12


def test_roundoff_scale_bend_cannot_turn_internal_force_into_axial_rotation():
    a = Atoms(
        "CuOCO",
        positions=[[0, 0, 0], [1, 1, 3], [2, 1, 3 + 1e-9], [3, 1, 3]],
        cell=[10, 10, 20],
        pbc=True,
    )
    # The tiny lever arm is below the inertia cutoff. Resolving it would
    # spuriously attribute the bending force to rotation about the O-O axis.
    bending = [[0, .1, 0], [0, -.2, 0], [0, .1, 0]]
    result = force_metrics(a, dict(adsorbate_indices=[1, 2, 3]), [[0, 0, 0], *bending])
    np.testing.assert_allclose(result["raw"]["rotation"], 0, atol=1e-12)
    np.testing.assert_allclose(result["raw"]["internal"], bending, atol=1e-12)


def test_visited_directions_do_not_count_as_distinct_poses_or_budget_omissions(tmp_path):
    with _router(tmp_path) as run:
        base = _cu_surface(run)["structure"]
        for tilt, repeats in [(0, 4), (0.04, 0)]:
            m = Snapshot.from_payload(
                structure_id="CO",
                species=["C", "O"],
                lattice_angstrom=(np.eye(3) * 10).tolist(),
                fractional_coordinates=[[0, 0, 0], [tilt, 0, 0.114]],
                pbc=(False, False, False),
            )
            args = dict(
                request_id="CO",
                slab=base,
                adsorbate=m.model_dump(mode="json"),
                site_kinds=["ontop"],
                symm_reduce=0,
                orientation_anchor_index=0,
                distance_angstrom=1.8,
                surface_supercell=[2, 2, 1],
                coverage_fractions=[0.25],
                max_configurations=6,
                azimuth_angles_deg=[0, 120, 240],
                retain_equivalent_seeds=True,
            )
            rows = run("vasp_modeling_adsorbate_candidates", args)["candidates"]
            assert len(set(row["candidate_id"] for row in rows)) == 6
            assert [r["metadata"]["site_combination_index"] for r in rows] == [0, 0, 0, 1, 1, 1]
            for row in rows:
                meta = row["metadata"]
                coverage = meta["enumeration"]
                assert coverage["repeated_directions_at_same_sites"] == repeats
                assert coverage["visited"] == coverage["unsampled"] == 6
                assert coverage["equivalent_seeds_omitted"] == 0
                assert meta["first_matching_azimuth_deg"] == (
                    meta["azimuth_angle_deg"] if tilt else 0
                )
                assert [item["role"] for item in row["structure"]["atom_identity"][-2:]] == [
                    "adsorbate"
                ] * 2


def test_periodic_duplicate_requires_same_cell_in_either_batch_order(tmp_path):
    args, base = _args(tmp_path, "NCO")
    del args["reference"]
    image = base.copy()
    image.positions[3:] += base.cell[0]
    strained = image.copy()
    strained.cell[0, 0] += 1e-4
    paths = [
        args.pop("structure_path"),
        _save(tmp_path, "POSCAR.image", image),
        _save(tmp_path, "POSCAR.strained", strained),
    ]
    args["adsorption"]["symprec_A"] = 1e-6
    with _router(tmp_path) as run:
        for order, expected in [(paths, [[0, 1], [2]]), (paths[::-1], [[0], [1, 2]])]:
            report = run(BATCH, dict(args, structure_paths=order))["equivalence"]
            assert report["status"] == "ok"
            assert report["groups"] == expected
            assert report["duplicate_fraction"] == pytest.approx(1 / 3)
