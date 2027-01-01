from __future__ import annotations

import asyncio
import base64
import io
import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from ase import units
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io.extxyz import read_extxyz, write_extxyz
from chem_compute_ml.mlp_fitting import (
    _load,
    fit_mlp,
    frame_from_force_reference,
    frame_from_vasp_ionic_health,
    labeled_frames_from_extxyz,
    load_mlp_calculator,
    score_mlp_frames,
    validate_mlp,
)
from chem_compute_ml.mlp_fitting_data import (
    MlpError,
    MlpLabeledFrame,
    canonical_labels,
    digest,
    mace_label_extxyz,
    split_geometry_key,
)


def frame(i, distance, split="train", *, species=("Na", "Cl")):
    force = 0.6 * (distance - 2.6)
    return {
        "frame_id": f"frame-{i}",
        "parent_id": f"parent-{i}",
        "trajectory_id": f"traj-{i}",
        "split": split,
        "source": {
            "evidence_kind": "synthetic",
            "source_ref": f"fixture:pair:{i}",
            "source_sha256": digest(["harmonic-source", i]),
            "source_frame_index": 0,
            "source_version": "harmonic.v1",
            "method_ref": "analytic-harmonic",
            "energy_reference": "analytic-equilibrium",
            "energy_kind": "total_energy",
            "electronic_converged": True,
        },
        "geometry": {
            "species": list(species),
            "positions_angstrom": [[0, 0, 0], [distance, 0, 0]],
            "cell_angstrom": [[9, 0, 0], [0, 9, 0], [0, 0, 9]],
            "pbc": [True] * 3,
        },
        "energy": -3 + 0.3 * (distance - 2.6) ** 2,
        "energy_unit": "eV",
        "forces": [[force, 0, 0], [-force, 0, 0]],
        "force_unit": "eV/angstrom",
        "force_basis": "raw",
        "stress": [force * distance / 729, 0, 0, 0, 0, 0],
        "stress_unit": "eV/angstrom^3",
        "stress_sign": "tensile_positive",
    }


def test_mace_export_normalizes_order_units_weights_and_missing_stress():
    mixed = frame(17, 2.71)
    mixed.update(
        energy=-0.25, energy_unit="Ha", force_unit="Ha/bohr",
        forces=[[0.03, -0.02, 0.01], [-0.03, 0.02, -0.01]],
        force_species=["Cl", "Na"], label_to_geometry=[1, 0],
        stress=[1, -2, 3, -4, 5, -6], stress_unit="kbar", stress_sign="pressure_positive",
        sample_weight=0.25,
    )
    unlabeled_stress = {**frame(18, 2.8), "stress": None, "stress_unit": None, "stress_sign": None}
    text, missing = mace_label_extxyz([
        {"frame": row, "label_sha256": digest(row)} for row in (mixed, unlabeled_stress)
    ])
    known, unknown = read_extxyz(io.StringIO(text), slice(None))
    assert missing == 1 and "REF_stress" not in unknown.info
    assert known.get_chemical_symbols() == ["Na", "Cl"]
    assert known.info["label_digest"] == f"sha256:{digest(mixed)}"
    assert known.info["config_weight"] == 0.25
    assert known.info["REF_energy"] == pytest.approx(-0.25 * units.Hartree)
    np.testing.assert_allclose(
        known.arrays["REF_forces"], np.asarray(mixed["forces"][::-1]) * units.Hartree / units.Bohr,
        rtol=0, atol=5e-9,
    )
    np.testing.assert_allclose(known.info["REF_stress"], -0.1 * units.GPa * np.asarray(mixed["stress"]))


@pytest.fixture(scope="module")
def spec():
    return {
        "frames": [frame(i, r) for i, r in enumerate((2.25, 2.48, 2.67, 2.92))]
        + [frame(8, 2.75, "validation"), frame(9, 2.55, "test")],
        "seed": 17,
        "epochs": 14,
        "learning_rate": 0.01,
        "force_weight": 2,
        "stress_weight": 10,
        "min_distance_angstrom": 1.5,
        "atomic_reference_ev": {"Na": -1.5, "Cl": -1.5},
    }


@pytest.fixture(scope="module")
def fitted(spec):
    pytest.importorskip("chgnet")
    result = fit_mlp(spec)
    assert result["status"] == "ok", result
    return result


def test_sevennet_fit_and_optimizer_step_resume(spec, request):
    pytest.importorskip("sevenn")
    import torch

    # Mirror the single-thread worker for this two-atom restart comparison.
    # Avoid a machine-wide OpenMP pool per parallel pytest worker.
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    request.addfinalizer(lambda: torch.set_num_threads(threads))
    fit_request = {
        **spec, "backend": "sevennet", "epochs": 3,
        "learning_rate_decay": {"step_size_epochs": 1, "gamma": 0.8},
    }
    snapshots = {}
    full = fit_mlp(fit_request, on_step=(2, lambda step, state: snapshots.update({step: state})))
    assert full["status"] == "ok", full
    assert snapshots[2]["offset"] == 2 and snapshots[2]["losses"] == []
    resumed = fit_mlp(fit_request, snapshot=snapshots[6], on_step=(2, lambda *_: None))
    assert resumed["status"] == "ok", resumed
    assert resumed["training_recovery"]["resumed_optimizer_steps"] == 6
    assert resumed["model_sha256"] == full["model_sha256"]
    assert resumed["epoch_weighted_mse"] == full["epoch_weighted_mse"]
    assert resumed["validation"] == full["validation"]
    charged = deepcopy(fit_request)
    # NaCl has 28 electrons when neutral, so the charged configuration is a doublet.
    for row in charged["frames"]:
        row["source"]["electronic_state"] = {"charge": 1, "multiplicity": 2}
    assert fit_mlp(charged)["code"] == "sevennet_requires_neutral_singlet_labels"
    artifact, model_sha = full["artifact"], full["model_sha256"]
    atoms = MlpLabeledFrame.model_validate(frame(17, 2.71)).geometry.to_ase()
    atoms.calc = load_mlp_calculator(artifact, model_sha)
    force = atoms.get_forces()
    stress = atoms.get_stress()
    np.testing.assert_allclose(force.sum(axis=0), 0, atol=1e-7)
    step = 0.003
    energies = []
    for direction in (1, -1):
        moved = atoms.copy()
        moved.calc = atoms.calc
        moved.positions[1, 0] += direction * step
        energies.append(moved.get_potential_energy())
    assert force[1, 0] == pytest.approx(-(energies[0] - energies[1]) / (2 * step), abs=1e-4)
    energies = []
    for direction in (1, -1):
        moved = atoms.copy()
        moved.calc = atoms.calc
        cell = atoms.cell.array.copy()
        cell[0] += direction * step * cell[1]
        moved.set_cell(cell, scale_atoms=True)
        moved.positions[1, 1] += 0.26
        energies.append(moved.get_potential_energy())
    atoms.positions[1, 1] += 0.26
    shear_stress = (energies[0] - energies[1]) / (2 * step * atoms.get_volume())
    # The offset is added after the shear and preserves the affine strain derivative.
    assert atoms.get_stress()[5] == pytest.approx(shear_stress, abs=1e-6)
    assert np.isfinite(stress).all()


def test_charge_net_fit_independent_evaluation_and_fine_tune(spec, fitted):
    assert fitted["epoch_weighted_mse"][-1] < fitted["epoch_weighted_mse"][0]
    assert fitted["validation"]["metrics"]["test"]["overall"]["stress_label_frames"] == 1
    assert fitted["scientific_qualification"] == "not_assessed"
    assert fitted["evidence_kinds"] == ["synthetic"]
    repeated = fit_mlp(spec)
    assert repeated["model_sha256"] == fitted["model_sha256"]
    artifact = json.loads(json.dumps(fitted["artifact"], allow_nan=False))
    sha = fitted["model_sha256"]
    assert (
        validate_mlp(artifact, sha, [spec["frames"][-1]])["code"]
        == "evaluation_overlaps_prior_dataset"
    )
    held_out = validate_mlp(artifact, sha, [frame(12, 2.81, "test")])
    assert held_out["status"] == "ok", held_out
    tune = {
        **spec,
        "epochs": 2,
        "learning_rate": 0.004,
        "frames": [frame(15, 2.79), frame(16, 2.59, "test")],
    }
    updated = fit_mlp(tune, initial_artifact=artifact, initial_sha256=sha)
    assert updated["status"] == "ok", updated
    assert updated["artifact"]["previous_model_sha256"] == sha
    assert updated["artifact"]["weights_f32le_base64"] != artifact["weights_f32le_base64"]
    tune["frames"][-1] = spec["frames"][-1]
    rejected = fit_mlp(tune, initial_artifact=artifact, initial_sha256=sha)
    assert rejected["code"] == "evaluation_overlaps_prior_dataset"
    tune["frames"] = [{**spec["frames"][-1], "split": "train"}, frame(17, 2.58, "test")]
    rejected = fit_mlp(tune, initial_artifact=artifact, initial_sha256=sha)
    assert rejected["code"] == "fine_tune_overlaps_prior_holdout"


def test_raw_atom_mapping_units_and_pressure_sign():
    sample = frame(1, 2.7)
    sample.update(
        label_to_geometry=[1, 0],
        force_species=["Cl", "Na"],
        energy=1,
        energy_unit="Ha",
        forces=[[2, 3, 4], [5, 6, 7]],
        force_unit="Ha/bohr",
        stress=[10, 0, 0, 0, 4, 0],
        stress_unit="kbar",
        stress_sign="pressure_positive",
    )
    _, energy, force, stress = canonical_labels(MlpLabeledFrame.model_validate(sample))
    assert energy == units.Hartree
    np.testing.assert_allclose(force, np.array([[5, 6, 7], [2, 3, 4]]) * units.Hartree / units.Bohr)
    assert stress[0, 0] == pytest.approx(-units.GPa)
    assert stress[0, 2] == pytest.approx(-0.4 * units.GPa)
    sample["force_species"] = ["Na", "Cl"]
    with pytest.raises(MlpError, match="force_species_mismatch"):
        canonical_labels(MlpLabeledFrame.model_validate(sample))


@pytest.mark.parametrize(
    "group,field",
    [
        ("parent", "parent_id"),
        ("trajectory", "trajectory_id"),
        ("source", "source_sha256"),
    ],
)
def test_group_leakage_is_rejected(spec, group, field):
    request = deepcopy(spec)
    first, last = request["frames"][0], request["frames"][-1]
    if group == "source":
        last["source"][field] = first["source"][field]
        last["source"]["source_frame_index"] = 1
    else:
        last[field] = first[field]
    assert fit_mlp(request)["code"] == f"cross_split_{group}_leakage"


@pytest.mark.parametrize("translation,angle", [(0, 0), (0.345, 0), (0.345, 0.58)])
def test_reordered_periodic_duplicate_is_rejected(spec, translation, angle):
    request = deepcopy(spec)
    duplicate = deepcopy(request["frames"][0]["geometry"])
    duplicate["species"].reverse()
    duplicate["positions_angstrom"].reverse()
    duplicate["positions_angstrom"][0][0] += 9
    for point in duplicate["positions_angstrom"]:
        point[0] += translation
        point[1] -= translation
    c, s = np.cos(angle), np.sin(angle)
    rotation = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    for key in ("positions_angstrom", "cell_angstrom"):
        duplicate[key] = (np.asarray(duplicate[key]) @ rotation).tolist()
    request["frames"][-1]["geometry"] = duplicate
    assert fit_mlp(request)["code"] == "cross_split_duplicate_geometry"


def test_single_element_split_identity_matches_persisted_key():
    from ase import Atoms

    atoms = Atoms(
        "Cu128", positions=np.random.default_rng(128).normal(size=(128, 3)),
        cell=[9, 9, 9], pbc=True,
    )
    key = split_geometry_key(atoms)
    assert key == "bbf1e7a9050711dbff06ec5eff23a39ca9d6a2c88d533e41a83c6576cd3a068a"
    assert split_geometry_key(atoms[::-1]) == key


@pytest.mark.parametrize("formula", ["Cu64", "Cu8O56", "O8Cu56", "Cu32O32", "Si7O14"])
def test_split_identity_keeps_lexicographic_ties_and_periodic_rounding(formula):
    from collections import Counter

    from ase import Atoms

    atoms = Atoms(formula, cell=[[9, 0, 0], [1, 8, 0], [0, 1, 9]], pbc=True)
    rng = np.random.default_rng(215)
    for xs in (None, [0, 0.25, 0.5], [0, -1e-8, 0.99999996, 1.00000005]):
        coords = rng.normal(size=(len(atoms), 3))
        if xs is not None:
            coords[:, 0] = rng.choice(xs, len(atoms))
        atoms.set_scaled_positions(coords)
        atoms = atoms[rng.permutation(len(atoms))]
        scaled = atoms.get_scaled_positions(wrap=False)
        numbers = atoms.numbers.tolist()
        counts = Counter(numbers)
        anchor = min(counts, key=lambda n: (counts[n], n))
        candidates = (
            sorted(zip(numbers, (((scaled - point) % 1).round(7) % 1).tolist(), strict=True))
            for point in scaled[atoms.numbers == anchor]
        )
        expected = digest(["rigid_motion_invariant", (atoms.cell.array @ atoms.cell.array.T).tolist(), min(candidates)])
        assert split_geometry_key(atoms) == expected


def test_force_energy_and_stress_finite_differences(fitted):
    row = MlpLabeledFrame.model_validate(frame(15, 2.51))
    atoms = row.geometry.to_ase()
    atoms.calc = load_mlp_calculator(fitted["artifact"], fitted["model_sha256"])
    forces = atoms.get_forces()
    dd = 0.003
    origin = atoms.positions.copy()
    atoms.positions[1, 0] += dd
    plus = atoms.get_potential_energy()
    atoms.positions[1, 0] -= 2 * dd
    minus = atoms.get_potential_energy()
    assert forces[1, 0] == pytest.approx(-(plus - minus) / (2 * dd), abs=8e-5)
    atoms.positions[:] = origin
    stress = atoms.get_stress()
    cell, volume = atoms.cell.copy(), atoms.get_volume()
    dd = 0.0003
    energies = []
    for sign in (1, -1):
        stretched = cell.copy()
        stretched[0, 0] *= 1 + sign * dd
        atoms.set_cell(stretched, scale_atoms=True)
        energies.append(atoms.get_potential_energy())
    assert stress[0] == pytest.approx((energies[0] - energies[1]) / (2 * dd * volume), abs=8e-6)


def test_reloaded_calculator_matches_chgnet_ase_adapter(fitted):
    from chgnet.model.dynamics import CHGNetCalculator

    artifact, sha = fitted["artifact"], fitted["model_sha256"]
    model, _ = _load(artifact, sha)
    atoms = MlpLabeledFrame.model_validate(frame(11, 2.61)).geometry.to_ase()
    atoms.calc = CHGNetCalculator(model=model.eval(), use_device="cpu", on_isolated_atoms="error")
    expected_energy, expected_forces, expected_stress = (
        atoms.get_potential_energy(),
        atoms.get_forces(),
        atoms.get_stress(),
    )
    atoms.calc = load_mlp_calculator(artifact, sha)
    # The configured Na and Cl atomic references contribute -3 eV per cell.
    assert atoms.get_potential_energy() == pytest.approx(expected_energy - 3, abs=1e-7)
    np.testing.assert_allclose(atoms.get_forces(), expected_forces, atol=1e-7)
    np.testing.assert_allclose(atoms.get_stress(), expected_stress, atol=1e-8)


def test_digest_and_payload_tampering_and_domain_rejections(fitted):
    artifact = fitted["artifact"]
    sha = fitted["model_sha256"]
    broken = {**artifact, "weights_f32le_base64": base64.b64encode(b"pickle").decode()}
    with pytest.raises(MlpError, match="model_digest_mismatch"):
        load_mlp_calculator(broken, sha)
    with pytest.raises(MlpError, match="weight_size_mismatch"):
        load_mlp_calculator(broken, digest(broken))
    blob = bytearray(base64.b64decode(artifact["weights_f32le_base64"]))
    blob[:4] = np.array([np.nan], dtype="<f4").tobytes()
    broken["weights_f32le_base64"] = base64.b64encode(blob).decode()
    with pytest.raises(MlpError, match="nonfinite_weights"):
        load_mlp_calculator(broken, digest(broken))
    rows = [
        frame(11, 2.69)["geometry"],
        frame(12, 2.68, species=("Cl", "Cl"))["geometry"],
        frame(13, 0.9)["geometry"],
        frame(14, 2.69)["geometry"],
        frame(15, 3.8)["geometry"],
    ]
    rows[3]["pbc"][2] = False
    result = score_mlp_frames(artifact, sha, rows)
    assert result["status"] == "partial"
    assert [r.get("code") for r in result["records"]] == [
        None,
        "composition_outside_training_domain",
        "distance_below_support_limit",
        "full_periodicity_required",
        "neighbor_distance_outside_training_domain",
    ]


def test_score_binds_force_order_and_isolates_duplicate_vectors(fitted):
    geom = frame(13, 2.69)["geometry"]
    reverse = deepcopy(geom)
    for key in ("species", "positions_angstrom"):
        reverse[key].reverse()
    result = score_mlp_frames(fitted["artifact"], fitted["model_sha256"], [geom, reverse, geom])
    assert (result["loads"], result["evaluated_frames"], result["reused_frames"]) == (1, 2, 1)
    a, b, duplicate = result["records"]
    assert a["geometry_sha256"] == b["geometry_sha256"]
    np.testing.assert_allclose(a["forces_ev_per_angstrom"], b["forces_ev_per_angstrom"][::-1], atol=2e-6)
    assert a["forces_ev_per_angstrom"][0] is not duplicate["forces_ev_per_angstrom"][0]
    assert a["model_sha256"] == b["model_sha256"] == fitted["model_sha256"]
    assert a["ordered_geometry_sha256"] != b["ordered_geometry_sha256"]
    assert a["ordered_geometry_sha256"] == duplicate["ordered_geometry_sha256"]


def test_duplicate_support_failures_reuse_only_deterministic_checks(fitted, monkeypatch):
    import chem_compute_ml.mlp_fitting as mlp_fitting
    from chem_compute_ml.mlp_workflow import _summary

    bad = frame(11, 0.9)["geometry"]
    good = frame(12, 2.69)["geometry"]
    original = mlp_fitting._prediction
    calls = []

    def intermittent(atoms, calculator):
        calls.append(len(atoms))
        if len(calls) == 1:
            raise RuntimeError("intermittent error")
        return original(atoms, calculator)

    monkeypatch.setattr(mlp_fitting, "_prediction", intermittent)
    result = score_mlp_frames(fitted["artifact"], fitted["model_sha256"], [good, good, bad, good, bad])
    assert result["status"] == "partial"
    assert len(calls) == result["evaluated_frames"] == 3
    assert result["reused_frames"] == 2 and result["reused_rejections"] == 1
    assert [row["status"] for row in result["records"]] == ["failed", "ok", "blocked", "ok", "blocked"]
    assert _summary(result)["frame_failures"] == {
        "backend_failure": {"count": 1, "first_offset": 0},
        "distance_below_support_limit": {"count": 2, "first_offset": 2},
    }


def test_upstream_force_receipt_contract():
    sample = frame(0, 2.64)
    raw = {
        "geometry": sample["geometry"],
        "force_basis": "raw",
        "forces_ev_per_angstrom": sample["forces"],
        "active_mask": [[False] * 3, [True] * 3],
    }
    args = {
        key: sample[key] for key in ("source", "frame_id", "parent_id", "trajectory_id", "split")
    }
    result = frame_from_force_reference(raw, energy_ev=sample["energy"], **args)
    assert result["forces"] == sample["forces"]
    assert result["geometry"] == sample["geometry"]
    with pytest.raises(MlpError, match="raw_force_reference_required"):
        frame_from_force_reference({**raw, "force_basis": "projected"}, energy_ev=0, **args)


async def _source_router_vasp_health(workdir):
    from mcp.client.stdio import stdio_client
    from packages.chem_compute_core.tests._mcp_test_helpers import source_router_stdio_parameters

    from mcp import ClientSession

    root = Path(__file__).resolve().parents[3]
    server = source_router_stdio_parameters(
        workdir, CHEM_COMPUTE_REPO_ROOT=str(root), CHEM_COMPUTE_AUTHORITY_DB="",
    )
    async with stdio_client(server) as (reader, writer), ClientSession(reader, writer) as client:
        await client.initialize()
        servers = (
            await client.call_tool("chem_compute_list_servers", {"compact": True})
        ).structuredContent
        assert "vasp" in servers["servers"]
        tool = "vasp_diagnose_convergence"
        discovery = await client.call_tool(
            "chem_compute_list_tools", {"server": "vasp", "tool": tool, "detail": "full"}
        )
        assert (
            "include_force_reference"
            in discovery.structuredContent["tools"][0]["inputSchema"]["properties"]
        )
        receipt = await client.call_tool(
            "chem_compute_call_tool",
            {
                "server": "vasp",
                "tool": tool,
                "arguments": {
                    "workdir": str(workdir),
                    "include_force_reference": True,
                },
            },
        )
        assert not receipt.isError, receipt
        return receipt.structuredContent["result"]["trajectory_health"]


def test_vasp_parser_same_step_free_energy_and_raw_force(tmp_path):
    (tmp_path / "POSCAR").write_text(
        "NaCl\n1\n9 0 0\n0 9 0\n0 0 9\nNa Cl\n1 1\n"
        "Selective dynamics\nCartesian\n0 0 0 F F F\n2.5 0 0 T T T\n"
    )
    outcar = tmp_path / "OUTCAR"
    records = [
        "VRHFIN =Na: s\n VRHFIN =Cl: p\n ions per type = 1 1\n"
        "direct lattice vectors     reciprocal lattice vectors\n"
        "9 0 0 .111 0 0\n0 9 0 0 .111 0\n0 0 9 0 0 .111\n"
    ]
    for step, distance, force, energy in ((1, 2.5, -0.25, -3.7), (2, 2.55, -0.15, -4.0)):
        records.append(
            f"Iteration {step}( 1)\n free energy TOTEN = {energy} eV\n"
            " aborting loop because EDIFF is reached\n POSITION    TOTAL-FORCE\n ----\n"
            f" 0 0 0 {force} 0 0\n {distance} 0 0 {-force} 0 0\n ----\n"
            f" free energy TOTEN = {energy} eV\n LOOP+: cpu time 1.0: real time 2.0\n"
        )
    outcar.write_text("".join(records))
    health = asyncio.run(_source_router_vasp_health(tmp_path))
    args = {
        "source": {
            **frame(2, 2.5)["source"],
            "source_sha256": sha256(outcar.read_bytes()).hexdigest(),
            "source_version": "vasp.ionic-health.v1",
            "energy_kind": "free_energy",
            "method_ref": "fixture:synthetic-vasp",
            "energy_reference": "simulated-TOTEN",
        },
        "frame_id": "fixture:first",
        "parent_id": "fixture:parent",
        "trajectory_id": "fixture:run",
        "split": "train",
    }
    actual = frame_from_vasp_ionic_health(health, **args)
    assert actual["energy"] == -3.7
    assert actual["forces"][0] == [-0.25, 0, 0]  # retained on the fixed site
    assert actual["geometry"]["positions_angstrom"][1] == [2.5, 0, 0]
    health["segments"][0]["frames"][0]["free_energy_ev"] = None
    with pytest.raises(MlpError, match="same_frame_vasp_energy_or_forces_missing"):
        frame_from_vasp_ionic_health(health, **args)


@pytest.mark.parametrize(("extra", "reason"), [
    ('stress="1 7 0 0 1 0 0 0 1"', "nonsymmetric_extxyz_stress"),
    ('stress="1 0 0 0 1 0 0 0 1" stress_sign=pressure_positive', "stress_sign"),
    ('stress="1 0 0 0 1 0 0 0 1" stress_unit=GPa', "stress_unit"),
    ("energy_unit=Ha", "energy_unit"),
    ("energy_basis=per_atom", "energy_basis"),
    ("force_unit=Ha/bohr", "force_unit"),
    ("force_basis=constrained", "force_basis"),
    ("scf_status=failed", "scf_status"),
    ("electronic_converged=F", "electronic_converged"),
    ("aimd_frame_id=other", "aimd_frame_id"),
    ("dft_source_kind=native_output", "dft_source_kind"),
    ("energy_kind=free_energy", "energy_kind"),
    ("force_units=Ha/bohr", "force_units"),
    ("force_unit=eV/angstrom forces_units=Ha/bohr", "forces_units"),
    ("forces_unit=Ha/bohr", "forces_unit"),
    ("origin_trajectory_ref=other", "origin_trajectory_ref"),
    ("forces_units=Ha/bohr forces_units=eV/angstrom", "duplicate_extxyz_key:forces_units"),
    ("origin_trajectory_ref=x origin_trajectory_ref=y", "duplicate_extxyz_key:origin_trajectory_ref"),
    ("length_unit=bohr", "invalid_extxyz"),
    ("coordinates=direct", "cartesian_xyz_required"),
    ("energy_units=Ry", "energy_units"),
    ('stress="1 0 0 0 1 0 0 0 1" stress_units=kbar', "stress_units"),
])
def test_ase_label_metadata_must_match_training_conventions(extra, reason):
    text = (
        "2\n"
        'Lattice="9 0 0 0 9 0 0 0 9" Properties=species:S:1:pos:R:3:forces:R:3 '
        f"energy=-3 {extra}\nNa 0 0 0 0 0 0\nCl 2.6 0 0 0 0 0\n"
    )
    checksum = sha256(text.encode()).hexdigest()
    row = frame(3, 2.6)
    binding = {key: row[key] for key in ("frame_id", "source", "split", "trajectory_id", "parent_id")}
    binding["source"]["source_sha256"] = checksum
    with pytest.raises(MlpError, match=reason):
        labeled_frames_from_extxyz(text, checksum, [binding])


def test_extxyz_dual_channel_free_energy_reaches_training_export():
    row = frame(3, 2.5)
    binding = {k: row[k] for k in ("frame_id", "source", "split", "trajectory_id", "parent_id")}

    def load(kind, fields):
        text = (
            '2\nLattice="9 0 0 0 9 0 0 0 9" Properties=species:S:1:pos:R:3:forces:R:3 '
            f"{fields}\nNa 0 0 0 0 0 0\nCl 2.5 0 0 0 0 0\n"
        )
        checksum = sha256(text.encode()).hexdigest()
        binding["source"].update(energy_kind=kind, source_sha256=checksum)
        return labeled_frames_from_extxyz(text, checksum, [binding])[0]

    fields = "energy=-3.001 free_energy=-3"
    assert load("sigma_zero_energy", fields)["energy"] == -3.001
    free = load("free_energy", fields)
    assert free["energy"] == -3
    exported, _ = mace_label_extxyz([dict(frame=free, label_sha256=digest(free))])
    assert next(read_extxyz(io.StringIO(exported))).info["REF_energy"] == -3
    assert load("free_energy", "energy=-4")["energy"] == -4  # single-field AIMD
    assert load("free_energy", "free_energy=-5")["energy"] == -5
    with pytest.raises(MlpError, match="free_energy_unit"):
        load("free_energy", fields + " free_energy_unit=eV/atom")
    with pytest.raises(MlpError, match="extxyz_energy_or_raw_forces_missing"):
        load("sigma_zero_energy", "free_energy=-5")


def test_labeled_extxyz_roundtrip_and_fail_closed():
    rows = [frame(3, 2.5), frame(4, 2.6)]
    binding_fields = ("frame_id", "source", "split", "trajectory_id", "parent_id")
    binding = [{key: row[key] for key in binding_fields} for row in rows]
    stream = io.StringIO()
    for row in rows:
        atoms, energy, forces, stress = canonical_labels(MlpLabeledFrame.model_validate(row))
        atoms.calc = SinglePointCalculator(atoms, energy=energy, forces=forces, stress=stress)
        write_extxyz(stream, atoms)
    text = stream.getvalue()
    checksum = sha256(text.encode()).hexdigest()
    for index, item in enumerate(binding):
        item["source"].update(source_sha256=checksum, source_frame_index=index)
    loaded = labeled_frames_from_extxyz(text, checksum, binding)
    assert len(loaded) == len(rows)
    for actual, expected in zip(loaded, rows, strict=True):
        np.testing.assert_allclose(actual["forces"], expected["forces"])
        np.testing.assert_allclose(actual["stress"], expected["stress"])
        assert actual["energy"] == expected["energy"]
    with pytest.raises(MlpError, match="extxyz_digest_mismatch"):
        labeled_frames_from_extxyz(text + " ", checksum, binding)
    with pytest.raises(MlpError, match="extxyz_atom_count_out_of_range"):
        malformed = "1000000000\n"
        labeled_frames_from_extxyz(malformed, sha256(malformed.encode()).hexdigest(), binding)
    binding[1]["split"] = "test"
    with pytest.raises(MlpError, match="cross_split_source_leakage"):
        labeled_frames_from_extxyz(text, checksum, binding)


def test_leave_one_parent_out_refits(spec, fitted):
    pool = [frame(100 + index, distance) for index, distance in enumerate((2.4, 2.55, 2.65, 2.8))]
    folds = []
    for i in range(len(pool)):
        test = {**pool[i], "split": "test"}
        fold = fit_mlp({**spec, "epochs": 4, "frames": [test, *pool[:i], *pool[i + 1 :]]})
        assert fold["status"] == "ok", fold
        metrics = fold["validation"]["metrics"]["test"]
        assert list(metrics["by_parent"]) == [test["parent_id"]]
        assert metrics["overall"]["frames"] == 1
        assert np.isfinite(metrics["overall"]["force_component_rmse_ev_per_angstrom"])
        folds.append(fold["model_sha256"])
    assert len(set(folds)) == len(pool)


def test_step_lr_epoch_restart_matches_uninterrupted_fit_and_rejects_damage(spec):
    pytest.importorskip("chgnet")
    request = {**spec, "epochs": 4, "learning_rate_decay": {"step_size_epochs": 2, "gamma": 0.5}}
    snapshots = {}

    def capture(epoch, snapshot):
        snapshots[epoch] = deepcopy(snapshot)

    continuous = fit_mlp(request, on_epoch=(2, capture))
    assert continuous["status"] == "ok", continuous
    assert snapshots[2]["scheduler"]["_last_lr"] == [0.005]
    resumed = fit_mlp(request, snapshot=snapshots[2], on_epoch=(2, lambda *_: None))
    assert resumed["status"] == "ok", resumed
    assert resumed["model_sha256"] == continuous["model_sha256"]
    assert resumed["epoch_weighted_mse"] == continuous["epoch_weighted_mse"]
    assert resumed["training_recovery"]["learning_rate_schedule"] == "step_lr"
    assert resumed["training_recovery"]["resumed_epochs"] == 2
    for kind in ("scheduler", "adam_length", "adam_shape", "torch_rng", "shuffle"):
        damaged = deepcopy(snapshots[2])
        if kind == "scheduler":
            damaged["scheduler"]["_last_lr"][0] *= 2
            expected = "scheduler_state"
        elif kind == "adam_length":
            damaged["adam"].pop()
            expected = "optimizer_state"
        elif kind == "adam_shape":
            next(state for state in damaged["adam"] if state)["exp_avg"] = [0, 1]
            expected = "optimizer_state"
        elif kind == "torch_rng":
            damaged["torch_cpu_rng"][0] = 256
            expected = "rng_state"
        else:
            damaged["shuffle"]["bit_generator"] = "MT19937"
            expected = "rng_state"
        rejected = fit_mlp(request, snapshot=damaged, on_epoch=(2, lambda *_: pytest.fail("trained after damaged checkpoint")))
        assert rejected["code"] == f"mlp_epoch_invalid_{expected}", (kind, rejected)


def test_ase_qe_gaussian_width_survives_fit_lineage_and_mace_export():
    from chem_compute_ml.mlp_fitting_data import check_dataset

    def read(index, fields):
        row = frame(index, 2.5)
        binding = {k: row[k] for k in ("frame_id", "source", "split", "trajectory_id", "parent_id")}
        text = (
            '2\nLattice="9 0 0 0 9 0 0 0 9" Properties=species:S:1:pos:R:3:forces:R:3 '
            f"free_energy=-3 {fields}\nNa 0 0 0 0 0 0\nCl {2.5+index*.1} 0 0 0 0 0\n"
        )
        sha = sha256(text.encode()).hexdigest()
        binding["source"].update(energy_kind="free_energy", source_sha256=sha)
        return labeled_frames_from_extxyz(text, sha, [binding])[0]

    fields = "qe_smearing=gaussian qe_degauss_ry="
    row = read(0, fields + ".02")
    assert row["source"]["qe_smearing_contract"] == dict(kind="gaussian", degauss_ry=.02)
    exported, _ = mace_label_extxyz([dict(frame=row, label_sha256=digest(row))])
    assert next(read_extxyz(io.StringIO(exported))).info["qe_degauss_ry"] == .02

    def check(other):
        check_dataset([MlpLabeledFrame.model_validate(r) for r in (row, other)], require_train=False)

    check(read(1, fields + ".020"))
    for different in (fields + ".04", fields + ".02000001", ""):
        with pytest.raises(MlpError, match="incompatible_qe_smearing_contract"):
            check(read(1, different))
    for invalid in ("qe_smearing=gaussian", "qe_degauss_ry=.02", fields + "0", fields + "NaN"):
        with pytest.raises(MlpError, match="invalid_extxyz_qe_smearing"):
            read(1, invalid)
