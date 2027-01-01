from __future__ import annotations

import hashlib
import json
import subprocess

import pytest
from chem_compute_ml.local_catalog import read_catalog, select_local_model
from chem_compute_ml.local_runtime import local_inference


@pytest.fixture
def local_models(tmp_path, monkeypatch):
    entries = []
    for name, family, subfamily in [
        ("aimnet2-0", "aimnet", "generic"),
        ("aimnet2-nse-0", "aimnet", "generic"),
        ("aimnet2-rxn-0", "aimnet", "generic"),
        ("aimnet2-pd-0", "aimnet", "generic"),
        ("orbmol-v2", "orb", "generic"),
        ("mace/mh-1", "mace", "mp"),
        ("mace/matpes-pbe", "mace", "mp"),
        ("mace/matpes-r2scan", "mace", "mp"),
        ("chgnet-0.3.0", "chgnet", "generic"),
        ("chgnet-r2scan", "chgnet", "generic"),
        ("pet-mad-m-v1.6.0", "upet", "generic"),
    ]:
        weight = tmp_path / (name.replace("/", "-") + ".model")
        weight.write_text("local checkpoint " + name)
        entries.append(
            {
                "id": name,
                "family": family,
                "subfamily": subfamily,
                "environment": "test",
                "weight_path": str(weight),
                "weight_sha256": hashlib.sha256(weight.read_bytes()).hexdigest(),
                "installation_receipt": "fixture",
                "model_heads": [["omat_pbe", "omol"]] if name == "mace/mh-1" else [],
                "artifact_metadata": {
                    "implemented_species": [1, 6, 7, 8, 46] if family=="aimnet" else [1, 3, 6, 7, 8, 14, 29, 46, 78],
                    "supports_charged_systems": name != "aimnet2-rxn-0",
                },
            }
        )
    handoff = tmp_path / "handoff.json"
    handoff.write_text(
        json.dumps(
            {
                "environments": [{"id": "test", "python": "/fixture/python"}],
                "models": entries,
                "native_tools": [],
            }
        )
    )
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"handoff_path": str(handoff)}))
    monkeypatch.setenv("CHEM_LOCAL_MODELS_CONFIG", str(config))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    return tmp_path


@pytest.mark.parametrize(
    "arguments,symbols,pbc,expected",
    [
        ({"charge": 0, "multiplicity": 1}, ["H", "O", "H"], [False] * 3, "aimnet2-0"),
        ({"charge": 0, "multiplicity": 2}, ["O", "H"], [False] * 3, "aimnet2-nse-0"),
        (
            {"charge": 0, "multiplicity": 1, "purpose": "reaction"},
            ["C", "H"],
            [False] * 3,
            "aimnet2-rxn-0",
        ),
        ({"charge": 0, "multiplicity": 1}, ["Li", "H"], [False] * 3, "orbmol-v2"),
        ({"reference_level": "pbe"}, ["Si"], [True] * 3, "mace/matpes-pbe"),
        ({"reference_level": "r2scan"}, ["Si"], [True] * 3, "mace/matpes-r2scan"),
        ({"model": "chgnet", "reference_level": "pbe"}, ["Cu"], [True] * 3, "chgnet-0.3.0"),
        ({"model": "chgnet", "reference_level": "r2scan"}, ["Cu"], [True] * 3, "chgnet-r2scan"),
        ({"purpose": "surface"}, ["Pt"], [True] * 3, "pet-mad-m-v1.6.0"),
    ],
)
def test_route_uses_composition_state_and_reference(
    local_models, arguments, symbols, pbc, expected
):
    assert select_local_model(arguments, symbols=symbols, pbc=pbc)["weight_ref"] == expected


def test_specialized_routes_require_matching_state_and_actual_heads(local_models):
    with pytest.raises(ValueError, match="cpcm_thf"):
        select_local_model(
            {"charge": 0, "multiplicity": 1}, symbols=["Pd", "H", "H"], pbc=[False] * 3
        )
    with pytest.raises(ValueError, match="neutral"):
        select_local_model({"weight_ref": "aimnet2-rxn-0", "charge": 1, "multiplicity": 1})
    with pytest.raises(ValueError, match="not_in_local_checkpoint"):
        select_local_model({"weight_ref": "mace/mh-1", "head": "rgd1_b3lyp"})
    assert read_catalog()["models"]["mace/mh-1"]["head"] == "omat_pbe"


def test_explicit_chgnet_reference_never_falls_back_to_the_family_default(local_models):
    with pytest.raises(ValueError, match="reference_level_not_supported_by_selected_model"):
        select_local_model(
            {"model": "chgnet", "reference_level": "b97-3c"},
            symbols=["Cu"],
            pbc=[True] * 3,
        )


@pytest.mark.parametrize("model", ["nequip", "allegro"])
def test_deployed_families_report_missing_registered_weight(local_models, model):
    with pytest.raises(ValueError, match="local_deployed_model_requires_explicit_weight_ref"):
        select_local_model({"model": model}, symbols=["Si"], pbc=[True] * 3)


def test_explicit_local_device_is_bound_without_silent_fallback(local_models):
    recipe = select_local_model(
        {"weight_ref": "mace/mh-1", "device": "cuda"}, symbols=["Cu"], pbc=[True] * 3
    )
    assert recipe["device"] == "cuda"
    with pytest.raises(ValueError, match="local_device_not_supported"):
        select_local_model(
            {"weight_ref": "mace/mh-1", "device": "auto"}, symbols=["Cu"], pbc=[True] * 3
        )
    with pytest.raises(ValueError, match="local_mps_fallback_requires_mps_device"):
        select_local_model(
            {"weight_ref": "mace/mh-1", "device": "cpu", "mps_fallback": True},
            symbols=["Cu"], pbc=[True] * 3,
        )
    precision = select_local_model(
        {"weight_ref": "mace/mh-1", "device": "mps", "dtype": "float32"},
        symbols=["Cu"], pbc=[True] * 3,
    )
    assert precision["device"] == "mps" and precision["dtype"] == "float32"
    for options in ({}, {"dtype": "float64", "mps_fallback": True}):
        with pytest.raises(ValueError, match="local_mace_mps_requires_float32_calculator"):
            select_local_model(
                {"weight_ref": "mace/mh-1", "device": "mps", **options}, symbols=["Cu"], pbc=[True] * 3,
            )
    with pytest.raises(ValueError, match="local_model_dtype_override_not_supported"):
        select_local_model(
            {"weight_ref": "chgnet-0.3.0", "dtype": "float32"},
            symbols=["Cu"], pbc=[True] * 3,
        )


def test_sevennet_explicit_precision_must_match_registration(local_models, monkeypatch):
    catalog = read_catalog()
    catalog["models"]["sevennet-test"] = dict(
        catalog["models"]["mace/mh-1"], model_id="sevennet", weight_ref="sevennet-test",
        variant="generic", dtype="float32", head=None, available_heads=[],
    )
    monkeypatch.setattr("chem_compute_ml.local_catalog.read_catalog", lambda: catalog)
    args = {"weight_ref": "sevennet-test", "device": "mps"}
    system = dict(symbols=["Si"], pbc=[True] * 3)
    assert select_local_model(dict(args, dtype="float32"), **system) == select_local_model(args, **system)
    with pytest.raises(ValueError, match="local_model_dtype_override_not_supported"):
        select_local_model(dict(args, dtype="float64"), **system)


def test_surface_applicability_limits(local_models):
    args = {"weight_ref": "chgnet-0.3.0", "purpose": "surface"}
    kwargs = dict(symbols=["Cu"], pbc=[True] * 3)
    report = select_local_model(args, **kwargs)["applicability"]
    assert report["element_coverage"] == "supported"
    assert report["decision_weight"] is None
    assert "surface_configurations_unvalidated" in report["limitations"]
    with pytest.raises(ValueError, match="cannot_enforce_magnetic_state"):
        select_local_model(dict(args, magnetic_state="antiferromagnetic"), **kwargs)
    with pytest.raises(ValueError, match="periodic_worker_cannot_condition"):
        select_local_model(dict(args, charge=1), **kwargs)


def test_model_scan_matches_reordered_perturbations_and_preserves_unmatched_ids():
    from chem_compute_ml.mlip_comparison import joint_score_agreement

    def model(ref, geometries):
        return dict(
            status="ok", input_sha256="input", weight_ref=ref,
            records=[
                dict(candidate_id=f"frame-{i}", geometry_sha256=geometry,
                     constraints_sha256="mask", weight_ref=ref, status="ok",
                     energy_ev=float(i), forces_ev_per_angstrom=[[0, 0, 1]])
                for i, geometry in enumerate(geometries)
            ],
        )

    first = model("m1", ["g1", "g2", "g3"])
    second = model("m2", ["g1", "g4", "g2"])
    report = joint_score_agreement([first, second], {"dry_run": False})
    assert [r["candidate_id"] for r in report["physical_agreement"]] == ["frame-0", "frame-1"]
    assert [(r["weight_ref"], r["geometry_sha256"]) for r in report["unmatched_candidate_refs"]] == [
        ("m1", "g3"), ("m2", "g4"),
    ]


def test_local_relaxation_binds_geometry_state_and_protects_output(local_models, monkeypatch):
    import chem_compute_ml.local_runtime as runtime
    import numpy as np
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import read, write

    source = local_models / "water.xyz"
    water = Atoms("OH2", positions=[[0, 0, 0], [0.8, 0, 0.6], [-0.8, 0, 0.6]])
    water.calc = SinglePointCalculator(water, energy=-50, forces=np.ones((3, 3)), stress=np.ones(6))
    water.info.update(
        REF_energy=-50, REF_stress=np.ones(6), config_weight=2, label_digest="original",
        parent_id="example", label_status="labeled", mlp_energy_ev=-50,
    )
    water.new_array("REF_forces", np.ones((3, 3)))
    write(source, water)
    original = source.read_bytes()
    output = local_models / "optimized.extxyz"
    calls = []

    def worker(command, **kwargs):
        payload = json.loads(kwargs["input_text"])
        calls.append(payload)
        row = {
            "candidate_id": "frame-0",
            "energy_ev": -5.0,
            "forces_ev_per_angstrom": [[0.01, 0.0, 0.0]] * 3,
            "geometry": {
                "species": ["O", "H", "H"],
                "positions_angstrom": [[0, 0, 0], [0.76, 0, 0.6], [-0.76, 0, 0.6]],
                "cell_angstrom": [[0, 0, 0]] * 3,
                "pbc": [False] * 3,
            },
            "optimizer_steps": 3,
            "optimizer_converged": False,
        }
        return subprocess.CompletedProcess(
            command,
            0,
            json.dumps({"status": "ok", "records": [row], "package_version": "fixture"}),
            "",
        )

    monkeypatch.setattr(runtime, "run_local_process", worker)
    request = {
        "structure": str(source),
        "project_root": str(local_models),
        "output": str(output),
        "charge": 0,
        "multiplicity": 1,
        "dry_run": False,
        "steps": 3,
    }
    result = local_inference(request, relax=True)
    assert result["records"][0]["force_basis"] == "raw"
    assert result["records"][0]["active_mask"] == [[True] * 3] * 3
    assert result["status"] == "ok"
    assert result["records"][0]["optimizer_converged"] is False
    endpoint = read(output)
    assert endpoint.positions[1, 0] == pytest.approx(0.76)
    assert endpoint.calc is None
    assert endpoint.info["label_status"] == "unlabeled" and endpoint.info["parent_id"] == "example"
    assert not {"REF_energy", "REF_stress", "config_weight", "label_digest", "mlp_energy_ev"} & endpoint.info.keys()
    assert "REF_forces" not in endpoint.arrays and source.read_bytes() == original
    assert calls[0]["charge"] == 0 and calls[0]["multiplicity"] == 1
    assert local_inference(request, relax=True)["blockers"] == ["local_output_exists"]
    assert len(calls) == 1

    dangling = local_models / "link.extxyz"
    dangling.symlink_to("elsewhere.extxyz")
    assert local_inference(dict(request, output=str(dangling)), relax=True)["blockers"] == [
        "local_output_exists"
    ]
    assert len(calls) == 1 and not dangling.exists()

    retry = local_models / "retry.extxyz"
    with monkeypatch.context() as interrupted:
        def fail_write(stream, *args, **kwargs):
            stream.write("3\nincomplete\n")
            raise OSError("interrupted")

        interrupted.setattr("ase.io.write", fail_write)
        failed = local_inference(dict(request, output=str(retry)), relax=True)
        assert failed["status"] == "failed" and not retry.exists()
    assert local_inference(dict(request, output=str(retry)), relax=True)["status"] == "ok"
    extra = local_models / "full-evidence.extxyz"
    with monkeypatch.context() as interrupted:
        def full(*args, **kwargs):
            raise OSError("no space for optional details")

        interrupted.setattr(runtime, "_compact_records", full)
        partial = local_inference(dict(request, output=str(extra), compact=True), relax=True)
    assert partial["status"] == "partial" and partial["execution_completed"]
    assert partial["records"][0]["energy_ev"] == -5.0
    assert "no space" in partial["compact_error"]
    assert partial["output_sha256"] == hashlib.sha256(extra.read_bytes()).hexdigest()


def test_concurrent_summary_reuses_science_and_preserves_run_totals(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    from chem_compute_ml.local_runtime import _compact_records

    def publish(index, energy=-1.5):
        record = dict(
            candidate_id="first", weight_ref="M", weights_sha256="1" * 64,
            energy_ev=energy, forces_ev_per_angstrom=[[0, 0, 1]],
            calculator_evaluations=int(not index), wall_seconds=index, cpu_seconds=index * 2,
        )
        if index:
            record.update(reused=True, original_wall_seconds=3, initial_score_reused=False)
        result = dict(records=[record], ranking=[0])
        _compact_records(result, tmp_path, summary=True)
        return result

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(publish, range(16)))
    paths = {r["details_path"] for r in results}
    assert len(paths) == 1
    path = Path(paths.pop())
    assert list(tmp_path.iterdir()) == [path]
    assert [r["frame_cpu_seconds"] for r in results] == [i * 2 for i in range(16)]
    assert [r["frame_wall_seconds"] for r in results] == list(range(16))
    assert {r["details_sha256"] for r in results} == {hashlib.sha256(path.read_bytes()).hexdigest()}
    assert json.loads(path.read_bytes())[0]["forces_ev_per_angstrom"] == [[0, 0, 1]]
    assert publish(1, energy=-1.4)["details_path"] != str(path)
    path.write_bytes(b"incomplete")
    repaired = publish(2)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == repaired["details_sha256"]


def test_preview_checks_state_and_never_starts_worker(local_models, monkeypatch):
    import chem_compute_ml.local_runtime as runtime
    from ase import Atoms
    from ase.io import write

    source = local_models / "radical.xyz"
    write(source, Atoms("OH", positions=[[0, 0, 0], [1, 0, 0]]))
    monkeypatch.setattr(
        runtime, "run_local_process", lambda *a, **k: pytest.fail("preview loaded a model")
    )
    request = {"structure": str(source), "charge": 0, "multiplicity": 2}
    assert local_inference(request)["status"] == "preview"
    request["multiplicity"] = 1
    assert "parity" in local_inference(request)["blockers"][0]


def test_relax_compact_keeps_initial_final_and_skips_loading_on_reuse(local_models, monkeypatch):
    import chem_compute_ml.local_runtime as runtime
    from ase import Atoms
    from ase.calculators.emt import EMT
    from ase.constraints import FixAtoms
    from ase.io import write

    from chem_compute_ml import local_worker

    source = local_models / "Cu2.extxyz"
    atoms = Atoms("Cu2", positions=[[0, 0, 0], [0, 0, 2]], cell=[8, 8, 12], pbc=True)
    atoms.set_constraint(FixAtoms([0]))
    write(source, atoms)
    atoms.calc = EMT()
    normal = atoms.get_forces()[1, 2]
    loads = []

    def calculator(payload):
        loads.append(payload["weight_ref"])
        return EMT(), "fixture"

    def worker(command, **kwargs):
        result = local_worker._run_payload(json.loads(kwargs["input_text"]))
        return subprocess.CompletedProcess(command, 0, json.dumps(result), "")

    monkeypatch.setattr(local_worker, "_calculator", calculator)
    monkeypatch.setattr(local_worker.importlib.metadata, "version", lambda _: "fixture")
    monkeypatch.setattr(local_worker, "runtime_resources", lambda: {"torch_num_threads": 1})
    monkeypatch.setattr(runtime, "run_local_process", worker)
    request = {
        "structure": str(source),
        "weight_ref": "chgnet-0.3.0",
        "steps": 2,
        "compact": True,
        "checkpoint": True,
        "dry_run": False,
        "adsorption": {
            "adsorbate_indices": [1],
            "ranges": {"Cu-Cu": [0.5, 1.3]},
            "limits": {"normal": 0.1},
        },
    }

    def run(name):
        result = local_inference({**request, "output": str(local_models / name)}, relax=True)
        assert result["status"] == "ok", result
        return result

    first = run("relax.extxyz")
    repeat = run("reused.extxyz")
    assert loads == ["chgnet-0.3.0"]
    assert first["model_loaded"] and not repeat["model_loaded"]
    assert repeat["runtime_resources"]["torch_num_threads"] is None
    assert repeat["model_load_seconds"] == 0 and repeat["reused_frames"] == 1
    assert repeat["records"][0]["calculator_evaluations"] == 0
    row = first["records"][0]
    assert "initial_force_metrics" not in row and "forces_ev_per_angstrom" not in row
    summary = row["adsorption_summary"]
    assert summary == repeat["records"][0]["adsorption_summary"]
    assert summary["initial"]["raw"]["normal"] == pytest.approx(normal)
    assert summary["initial"]["active"]["slab_max"] == 0
    assert summary["initial"]["advice"][0]["action"] == "increase_height"
    assert summary["final"]["com_height_A"] > summary["initial"]["com_height_A"]
    assert summary["trajectory"]["identity"] == "graph_preserved"
    assert not summary["trajectory"]["review"]["stability_verified"]
    assert summary["trajectory"]["force_drop_fraction"] > 0
    detail = runtime.Path(first["details_path"]).read_bytes()
    assert hashlib.sha256(detail).hexdigest() == first["details_sha256"]
    assert json.loads(detail)[0]["initial_force_metrics"]["raw"]["forces"][1][2] == pytest.approx(normal)

    # A standalone score of this input must agree with the optimizer's first frame.
    scored = local_inference(request)
    assert scored["records"][0]["adsorption_summary"] == {"initial": summary["initial"]}
    multi = dict(request, all_frames=True, compact=False)
    atoms.calc = None
    other = atoms.copy()
    other.positions[1, 2] += 0.2
    write(source, [atoms, other])
    first_batch = local_inference(multi)
    other.positions[1, 2] += 0.1
    write(source, [atoms, other])
    changed = local_inference(multi)
    assert changed["reused_frames"] == 1
    assert first_batch["records"][1]["energy_ev"] != changed["records"][1]["energy_ev"]
    write(source, [other, atoms])
    reordered = local_inference(multi)
    assert reordered["reused_frames"] == 2
    assert reordered["records"][0]["energy_ev"] == changed["records"][1]["energy_ev"]
    other.positions[1, 2] += 0.3
    write(source, [atoms, other])
    partial = local_inference(dict(multi, max_new_frames=0))
    assert partial["status"] == "partial" and partial["reused_frames"] == 1
    assert not partial["model_loaded"] and "ranking" not in partial
    resumed = local_inference(dict(multi, max_new_frames=1))
    assert resumed["status"] == "ok" and resumed["reused_frames"] == 1


def test_checkpoint_partial_hit_and_package_change(local_models, monkeypatch):
    from ase import Atoms
    from ase.calculators.emt import EMT
    from ase.io import write

    from chem_compute_ml import local_worker

    source = local_models / "batch.extxyz"
    write(source, [Atoms("Cu2", positions=[[0, 0, 0], [0, 0, z]]) for z in (2, 3, 4)])
    loads = []
    version = "test-v1"

    def calculator(payload):
        loads.append(payload["model_id"])
        return EMT(), version

    monkeypatch.setattr(local_worker, "_calculator", calculator)
    monkeypatch.setattr(local_worker, "_package_version", lambda _: version)
    monkeypatch.setattr(local_worker, "runtime_resources", lambda: {"torch_num_threads": 1})
    payload = {
        "model_id": "chgnet",
        "optimizer_id": "none",
        "checkpoint_dir": str(local_models),
        "candidates": [
            {"candidate_id": f"frame-{i}", "frame": i, "path": str(source)} for i in range(3)
        ],
    }
    local_worker._run_payload({**payload, "candidates": payload["candidates"][:1]})
    mixed = local_worker._run_payload(payload)
    assert len(loads) == 2
    assert [row.get("reused", False) for row in mixed["records"]] == [True, False, False]
    version = "test-v2"
    updated = local_worker._run_payload(payload)
    assert len(loads) == 3
    assert all(row["calculator_evaluations"] > 0 for row in updated["records"])
    assert not local_worker._run_payload(payload)["model_loaded"]
    assert len(loads) == 3

    key = hashlib.sha256(
        json.dumps([version, payload["candidates"][1]], sort_keys=True).encode()
    ).hexdigest()
    (local_models / key).write_text('{"record":')
    partial = local_worker._run_payload({**payload, "max_new_frames": 0})
    assert partial["status"] == "budget_exhausted" and partial["reused_frames"] == 1
    assert partial["rejected_checkpoint_ids"] == ["frame-1"]
    stale = (local_models / key).with_suffix(f".{local_worker.os.getpid()}.tmp")
    stale.write_text("interrupted publication")
    with monkeypatch.context() as failure:
        def interrupted_publish(*args):
            raise OSError("injected replace failure")

        failure.setattr(local_worker.os, "replace", interrupted_publish)
        with pytest.raises(OSError, match="injected replace failure"):
            local_worker._run_payload({**payload, "max_new_frames": 1})
    assert not list(local_models.glob(".frame-*.tmp"))
    assert (local_models / key).read_text() == '{"record":'
    repaired = local_worker._run_payload({**payload, "max_new_frames": 1})
    assert repaired["rejected_checkpoint_ids"] == ["frame-1"]
    assert [bool(r.get("reused")) for r in repaired["records"]] == [True, False, True]
    assert len(loads) == 5
    assert stale.read_text() == "interrupted publication"


def test_scan_checkpoint_tracks_geometry_when_indices_move(local_models, monkeypatch):
    from ase import Atoms
    from ase.calculators.emt import EMT
    from ase.io import write

    from chem_compute_ml import local_worker

    source = local_models / "scan.extxyz"
    write(source, Atoms("Cu2", positions=[[0, 0, 0], [0, 0, 2]]))
    monkeypatch.setattr(local_worker, "_calculator", lambda _: (EMT(), "fixture"))
    monkeypatch.setattr(local_worker, "_package_version", lambda _: "fixture")
    monkeypatch.setattr(local_worker, "runtime_resources", lambda: {})
    payload = dict(model_id="chgnet", optimizer_id="none", checkpoint_dir=str(local_models))

    def run(positions, limit):
        candidates = [
            dict(path=str(source), candidate_id=f"frame-{i}", frame=-1,
                 positions=[[0, 0, 0], [0, 0, z]])
            for i, z in enumerate(positions)
        ]
        return local_worker._run_payload(dict(payload, candidates=candidates, max_new_frames=limit))

    run([2, 3, 4], 3)
    refined = run([2, 2.5, 3, 4], 1)
    assert [bool(r.get("reused")) for r in refined["records"]] == [True, False, True, True]
    assert [r["candidate_id"] for r in refined["records"]] == [f"frame-{i}" for i in range(4)]


@pytest.mark.parametrize("record_stress", [False, True])
def test_exact_score_cache_seeds_relax_only_for_same_ordered_input(tmp_path, monkeypatch, record_stress):
    from ase import Atoms
    from ase.calculators.emt import EMT
    from ase.constraints import FixAtoms
    from ase.io.jsonio import encode

    from chem_compute_ml import local_worker

    version = "v1"
    monkeypatch.setattr(local_worker, "_calculator", lambda _: (EMT(), version))
    monkeypatch.setattr(local_worker, "_package_version", lambda _: version)
    monkeypatch.setattr(local_worker, "runtime_resources", lambda: {"torch_num_threads": 1})
    initial = Atoms("Cu2", positions=[[0, 0, 0], [0, 0, 2]], cell=[6, 6, 6], pbc=True)
    initial.set_constraint(FixAtoms(indices=[0]))
    request = dict(
        model_id="chgnet", checkpoint_dir=str(tmp_path), content_identity=True, optimizer_id="none",
        max_steps=1, fmax_ev_per_angstrom=0.001, capture_trajectory=True, record_stress=record_stress,
    )

    def compute(atoms, **options):
        data = {**request, **options}
        return local_worker._run_payload(dict(data, candidates=[
            {"candidate_id": "current", "encoded_frame": encode(atoms)},
        ]))

    score = compute(initial)
    assert score["records"][0]["calculator_evaluations"] == 1
    relax = compute(initial, optimizer_id="FIRE")
    assert relax["records"][0]["initial_score_reused"]
    assert relax["records"][0]["calculator_evaluations"] == 1
    assert relax["records"][0]["snapshots"][0]["raw_forces"] == score["records"][0]["forces_ev_per_angstrom"]
    if record_stress:
        stationary = compute(initial, optimizer_id="FIRE", max_steps=0)
        row = stationary["records"][0]
        assert row["calculator_evaluations"] == 0
        assert row["stress_tensile_ev_per_angstrom3"] == score["records"][0]["stress_tensile_ev_per_angstrom3"]
    reordered = initial[[1, 0]]
    mask = initial.copy()
    mask.set_constraint(FixAtoms(indices=[1]))
    boundary = initial.copy()
    boundary.pbc = [True, True, False]
    for altered in (reordered, mask, boundary):
        assert compute(altered, max_new_frames=0)["status"] == "budget_exhausted"
    assert compute(initial, charge=0, max_new_frames=0)["status"] == "budget_exhausted"
    version = "v2"
    assert compute(initial, max_new_frames=0)["status"] == "budget_exhausted"


def test_joint_score_is_local_explicit_and_preview_by_default(local_models, monkeypatch):
    import chem_compute_ml.local_runtime as runtime
    from ase import Atoms
    from ase.io import write
    from chem_compute_ml.mlip_runtime import mlip_score_structure, tools

    schema = next(t.input_schema for t in tools() if t.name == "mlip_score_structure")
    assert schema["properties"]["weight_refs"]["uniqueItems"]
    source = local_models / "Cu.extxyz"
    write(source, Atoms("Cu", cell=[5, 5, 5], pbc=True))
    refs = ["chgnet-0.3.0", "chgnet-r2scan"]
    monkeypatch.setattr(runtime, "run_local_process", lambda *a, **kw: pytest.fail("started model"))
    request = {"structure": str(source), "weight_refs": refs, "execution_site": "local"}
    for override in [
        {"execution_site": "remote"},
        {"model": "chgnet"},
        {"weight_ref": refs[0]},
        {"weight_refs": [refs[0]] * 2},
        {"weight_refs": ["", refs[0]]},
        {"weight_refs": [refs[0]]},
        {"force_floor_eV_A": -1},
    ]:
        assert mlip_score_structure({**request, **override})["status"] == "blocked"
    result = mlip_score_structure(request)
    assert result["status"] == "preview" and not result["execution_performed"]
    assert [m["weight_ref"] for m in result["models"]] == refs
    assert result["agreement"]["status"] == "not_evaluated"


def test_joint_score_preserves_failures_and_compares_per_weight(local_models, monkeypatch):
    import chem_compute_ml.local_runtime as runtime
    from ase import Atoms
    from ase.io import write
    from chem_compute_ml.mlip_runtime import mlip_score_structure

    source = local_models / "Cu.extxyz"
    frames = [Atoms("Cu", positions=[[0, 0, z]], cell=[5, 5, 5], pbc=True) for z in (1, 2)]
    write(source, frames)
    refs = ["chgnet-0.3.0", "missing", "mace/matpes-pbe", "chgnet-r2scan"]
    calls = []

    def worker(command, **kwargs):
        payload = json.loads(kwargs["input_text"])
        calls.append(payload)
        index = refs.index(payload["weight_ref"])
        if index == 2:
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        sign = -1 if index else 1
        rows = [
            {
                "candidate_id": f"frame-{i}",
                "energy_ev": index * 1000 + sign * i,
                "forces_ev_per_angstrom": [[0, 0, sign * (1 if i else 0.00001)]],
                "geometry": {
                    "species": ["Cu"],
                    "positions_angstrom": frame.positions.tolist(),
                    "cell_angstrom": frame.cell.tolist(),
                    "pbc": frame.pbc.tolist(),
                },
            }
            for i, frame in enumerate(frames)
        ]
        return subprocess.CompletedProcess(
            command, 0, json.dumps({"status": "ok", "records": rows, "package_version": "test"}), ""
        )

    monkeypatch.setattr(runtime, "run_local_process", worker)
    request = {
        "execution_site": "local",
        "structure": str(source),
        "weight_refs": refs,
        "checkpoint": True,
        "threads": 1,
        "all_frames": True,
        "compact": True,
        "dry_run": False,
        "force_floor_eV_A": 1e-4,
        "top_k": 1,
    }
    result = mlip_score_structure(request)
    assert result["status"] == "partial" and result["execution_performed"]
    assert [c["weight_ref"] for c in calls] == [refs[0], refs[2], refs[3]]
    assert all(c["threads"] == 1 for c in calls)
    assert len({c["checkpoint_dir"] for c in calls}) == 3
    models = result["models"]
    assert [m["status"] for m in models] == ["ok", "failed", "failed", "ok"]
    assert "not_installed" in models[1]["blockers"][0]
    assert models[2]["failure_class"] == "TimeoutExpired"
    assert all("forces_ev_per_angstrom" not in row for row in models[0]["records"])
    assert runtime.Path(models[0]["details_path"]).exists()
    agreement = result["agreement"]
    assert agreement["comparisons"][0]["pairwise_spearman"][0]["rho"] == pytest.approx(-1)
    assert agreement["retain_candidate_ids"] == ["frame-0", "frame-1"]
    zero, opposite = agreement["physical_agreement"]
    assert zero["direction"][0]["excluded"] == 1
    assert "force_std_eV_A" not in opposite
    assert opposite["max_force_std_eV_A"] == pytest.approx(2**0.5)
    assert opposite["direction"][0]["opposing_atoms"] == 1
    assert opposite["advice"] == "retain_alternatives_for_dft"

    scores = mlip_score_structure({**request, "weight_refs": [refs[0], refs[-1]]})
    assert scores["status"] == "ok" and scores["output_collected"] and scores["output_parsed"]
    assert scores["integrity_passed"] and not scores["publication_ready"]
    assert scores["input_hash"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert scores["agreement"]["top_k_union"] == ["frame-0", "frame-1"]
    insufficient = mlip_score_structure({**request, "weight_refs": refs[:2]})
    assert insufficient["status"] == "partial"
    assert insufficient["agreement"]["status"] == "insufficient_evidence"
    assert not insufficient["agreement"]["physical_agreement"]


def test_parallel_weights_wait_for_both_and_preserve_request_order(monkeypatch):
    from threading import Barrier, Event

    from chem_compute_ml import local_runtime as runtime

    entered = Barrier(2, timeout=3)
    fail = Event()

    def worker(request):
        entered.wait()
        if request["weight_ref"] == "first":
            assert fail.wait(3)
            raise subprocess.TimeoutExpired("worker", 1)
        fail.set()
        return dict(status="ok", records=[], process_started=True)

    monkeypatch.setattr(runtime, "local_inference", worker)
    request = dict(weight_refs=["first", "second"], model_workers=2, threads=1, dry_run=False)
    result = runtime.local_score_many(request)
    assert result["status"] == "partial"
    assert result["model_workers"] == 2
    assert [model["weight_ref"] for model in result["models"]] == ["first", "second"]
    assert result["failed_weight_refs"] == ["first"]
    blocked = runtime.local_score_many(dict(request, max_new_frames_total=1, checkpoint=True))
    assert blocked["blockers"] == ["parallel_models_require_threads_and_no_total_frame_budget"]


def test_grouped_frames_keep_per_group_rankings_and_summary_details(local_models, monkeypatch):
    import chem_compute_ml.local_runtime as runtime
    from ase import Atoms
    from ase.io import write
    from chem_compute_ml.mlip_runtime import mlip_score_structure

    source = local_models / "groups.extxyz"
    write(source, [Atoms("Cu", positions=[[0, 0, z]], cell=[5, 5, 5], pbc=True)
                   for z in (1, 2, 1)])
    calls = []

    def worker(command, **kwargs):
        payload = json.loads(kwargs["input_text"])
        calls.append(payload)
        rows = [
            dict(candidate_id=f"frame-{i}", energy_ev=float(i),
                 forces_ev_per_angstrom=[[0, 0, 0]],
                 geometry=dict(species=["Cu"], positions_angstrom=[[0, 0, z]],
                               cell_angstrom=[[5, 0, 0], [0, 5, 0], [0, 0, 5]],
                               pbc=[True] * 3))
            for i, z in enumerate((1, 2, 1))
        ]
        return subprocess.CompletedProcess(command, 0, json.dumps(
            {"status": "ok", "records": rows, "package_version": "groups"}), "")

    monkeypatch.setattr(runtime, "run_local_process", worker)
    result = mlip_score_structure(dict(
        execution_site="local", structure=str(source), all_frames=True,
        candidate_groups=["Ag", "Ag", "Cu"], weight_ref="chgnet-0.3.0",
        dry_run=False, result_view="summary",
    ))
    assert result["status"] == "ok"
    assert result["ranked_group_counts"] == {"Ag": 2, "Cu": 1}
    assert len(calls) == 1 and len(calls[0]["candidates"]) == 3
    assert "records" not in result and result["record_count"] == 3
    details = json.loads(runtime.Path(result["details_path"]).read_text())
    assert [row["relative_energy_ev"] for row in details] == [0, 1, 0]


@pytest.mark.parametrize("reorder", [False, True])
def test_grouped_frames_reject_constraint_drift(local_models, reorder):
    from ase import Atoms
    from ase.constraints import FixAtoms
    from ase.io import write
    from chem_compute_ml.mlip_runtime import mlip_score_structure

    source = local_models / "drift.extxyz"
    first = Atoms("CuH", positions=[[0, 0, 1], [0, 0, 3]], cell=[5, 5, 5], pbc=True)
    second = first.copy()
    first.set_constraint(FixAtoms(indices=[0]))
    if reorder:
        second = second[[1, 0]]
        second.set_constraint(FixAtoms(indices=[0]))
    write(source, [first, second])
    result = mlip_score_structure(dict(
        execution_site="local", structure=str(source), all_frames=True,
        candidate_groups=["same", "same"], weight_ref="chgnet-0.3.0", dry_run=True,
    ))
    assert result["status"] == "failed" and result["blockers"] == [
        "candidate_group_composition_boundary_or_constraints_mismatch"
    ]


def test_grouped_summary_skill_schema_and_recovery(local_models, monkeypatch):
    from pathlib import Path

    from ase import Atoms
    from ase.io import read, write

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    request = skill_example("chem-ml-real-compute-runbook", "mlip_score_structure", case="grouped_summary")
    source = local_models / request["arguments"]["structure"]
    write(source, [Atoms(symbol, positions=[[0, 0, 1]], cell=[5, 5, 5], pbc=True)
                   for symbol in ("Cu", "Cu", "Pd")])
    arguments = request["arguments"]
    arguments.update(structure=str(source), weight_refs=["chgnet-0.3.0", "chgnet-r2scan"], dry_run=True)
    process = start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(local_models)})
    try:
        initialize_mcp(process)
        servers = call_mcp_tool(process, "chem_compute_list_servers", {"compact": True}, 2)
        assert request["server"] in servers["servers"]
        catalog = call_mcp_tool(process, "chem_compute_list_tools",
            dict(server=request["server"], tool=request["tool"], detail="full"), 3)
        properties = catalog["tools"][0]["inputSchema"]["properties"]
        assert {"result_view", "candidate_groups", "expected_input_sha256", "model_workers"} <= properties.keys()
        assert properties["height_scan"]["properties"]["minimum_tie_tolerance_eV"]["minimum"] == 0
        arguments["candidate_groups"] = ["Cu-slab"] * 3
        invalid = call_mcp_tool(process, "chem_compute_call_tool", request, 4)["result"]
        assert invalid["status"] == "failed"
        assert all(m["blockers"] == ["candidate_group_composition_boundary_or_constraints_mismatch"]
                   for m in invalid["models"])
        arguments["candidate_groups"][-1] = "Pd-slab"
        recovered = call_mcp_tool(process, "chem_compute_call_tool", request, 5)["result"]
        assert recovered["status"] == "preview" and not recovered["process_started"]
        assert all(m["frame_count"] == 3 for m in recovered["models"])
        arguments["expected_input_sha256"] = recovered["input_hash"]
        source.write_bytes(source.read_bytes() + b"\n")
        stale = call_mcp_tool(process, "chem_compute_call_tool", request, 6)["result"]
        assert stale["status"] == "failed" and not stale["process_started"]
        assert all(m["blockers"] == ["local_structure_fingerprint_mismatch"] for m in stale["models"])
        arguments["expected_input_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
        assert call_mcp_tool(process, "chem_compute_call_tool", request, 7)["result"]["status"] == "preview"
        frames = read(source, index=":", do_not_split_by_at_sign=True)
        frames[-1].info["spin"] = 2
        write(source, frames)
        arguments["expected_input_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
        conflict = call_mcp_tool(process, "chem_compute_call_tool", request, 8)["result"]
        assert all(m["blockers"] == ["declare_structure_electronic_state_explicitly:spin"]
                   for m in conflict["models"])

        pose = skill_example("chem-ml-real-compute-runbook", "mlip_score_structure", case="pose")
        pose_source = local_models / "candidate.vasp"
        write(pose_source, Atoms("Cu3", positions=[[0, 0, 2], [1, 0, 2], [0, 0, 0]],
                                 cell=[6, 6, 10], pbc=True))
        pose["arguments"].update(structure=str(pose_source), weight_refs=arguments["weight_refs"], dry_run=True)
        scan = pose["arguments"]["height_scan"]
        offsets = scan["offsets_A"]
        scan["offsets_A"] = [0, 0, 0.1]
        incompatible = call_mcp_tool(process, "chem_compute_call_tool", pose, 9)["result"]
        assert all(m["blockers"] == ["require_3_to_128_strictly_increasing_offsets_A"] for m in incompatible["models"])
        scan["offsets_A"] = offsets
        replay = call_mcp_tool(process, "chem_compute_call_tool", pose, 10)["result"]
        assert replay["status"] == "preview"
        assert [m["frame_count"] for m in replay["models"]] == [5, 5]
    finally:
        process.terminate()
        process.communicate(timeout=10)


def test_indexed_extxyz_window_matches_ase_and_invalidates_on_rewrite(tmp_path):
    from ase import Atoms
    from ase.constraints import FixAtoms
    from ase.io import read, write
    from ase.io.jsonio import encode
    from chem_compute_ml.local_runtime import _extxyz_offsets, _read_frames

    path = tmp_path / "frames.extxyz"
    frames = [
        Atoms("CuN", positions=[[0, 0, 0], [1, 0, z]], cell=[6, 5, 7], pbc=True)
        for z in range(1, 5)
    ]
    frames[2].set_constraint(FixAtoms([0]))
    index = slice(2, 4)

    def compare():
        with path.open("rb") as stream:
            pin = hashlib.file_digest(stream, "sha256").hexdigest()
        expected = list(map(encode, read(path, index=index)))
        assert list(map(encode, _read_frames(path, index, pin))) == expected
        assert _extxyz_offsets(path, pin)
        return pin, expected

    write(path, frames)
    old_pin, expected = compare()
    frames[-1].positions[1, 2] += 0.02
    write(path, frames)
    new_pin, actual = compare()
    assert old_pin != new_pin and actual[0] == expected[0] and actual[1] != expected[1]
    path.write_bytes(path.read_bytes() + b"\n")
    pin = hashlib.sha256(path.read_bytes()).hexdigest()
    assert not _extxyz_offsets(path, pin)
    assert list(map(encode, _read_frames(path, index, pin))) == actual


@pytest.mark.parametrize("index", [-1, slice(0, 2)])
def test_local_score_reads_the_hashed_file_with_literal_at_sign(tmp_path, index):
    from ase import Atoms
    from ase.io import write
    from chem_compute_ml.local_runtime import _source_window

    source = tmp_path / "slab.xyz@CO.xyz"
    write(tmp_path / "slab.xyz", Atoms("Cu"))
    write(source, [Atoms("Si"), Atoms("Pd")], format="extxyz")
    pin = hashlib.sha256(source.read_bytes()).hexdigest()
    digest, frames = _source_window(source, index, {"expected_input_sha256": pin}, None)
    assert digest == pin
    expected = ["Pd"] if index == -1 else ["Si", "Pd"]
    assert [str(frame.symbols) for frame in frames] == expected

    # An unsupported literal suffix must not redirect to an existing trajectory.
    alias = source.rename(tmp_path / "slab.xyz@0")
    result = local_inference(dict(structure=str(alias), dry_run=True))
    assert result["status"] == "failed"
    assert result["blockers"] == ["unsupported_local_structure_format"]


def test_model_panel_shares_post_worker_hash_and_rejects_later_change(tmp_path, monkeypatch):
    from threading import Lock

    from ase import Atoms
    from ase.io import write

    from chem_compute_ml import local_runtime as runtime

    path = tmp_path / "structure.extxyz"
    write(path, Atoms("Cu", positions=[[0, 0, 0]]))
    snapshot = {"lock": Lock()}
    actual_digest = runtime.hashlib.file_digest
    calls = []

    def observed_digest(stream, name):
        calls.append(stream.name)
        return actual_digest(stream, name)

    monkeypatch.setattr(runtime.hashlib, "file_digest", observed_digest)
    digest, _ = runtime._source_window(path, -1, {}, snapshot)
    runtime._verify_source_after_worker(path, digest, snapshot)
    runtime._verify_source_after_worker(path, digest, snapshot)
    assert calls == [str(path)] * 3
    write(path, Atoms("Cu", positions=[[1, 0, 0]]))
    with pytest.raises(ValueError, match="local_inference_inputs_changed"):
        runtime._verify_source_after_worker(path, digest, snapshot)


def test_oversized_all_frames_stops_before_model_selection(local_models, monkeypatch):
    import chem_compute_ml.local_runtime as runtime
    from ase import Atoms
    from ase.io import write

    path = local_models / "too-many.traj"
    write(path, [Atoms("Cu", cell=[5, 5, 5], pbc=True)] * 140)
    observed = []
    read_frames = runtime._read_frames

    def bounded_read(*args):
        records = read_frames(*args)
        observed.append(len(records))
        return records

    monkeypatch.setattr(runtime, "_read_frames", bounded_read)
    monkeypatch.setattr(runtime, "select_local_model", lambda *a, **k: pytest.fail("started model selection"))
    result = local_inference(dict(structure=str(path), all_frames=True))
    assert observed == [129]
    assert result["blockers"] == ["local_inference_requires_1_to_128_frames_of_1_to_512_atoms"]


def test_embedded_electronic_conditions_do_not_bypass_model_selection(local_models):
    from ase import Atoms
    from ase.io import write

    path = local_models / "states.extxyz"
    neutral = Atoms("Cu", cell=[5, 5, 5], pbc=True)
    edited = neutral.copy()
    edited.info["charge"] = 1
    write(path, [neutral, edited])
    opts = dict(structure=str(path), all_frames=True, weight_ref="chgnet-0.3.0", dry_run=True)
    assert local_inference(opts)["blockers"] == ["declare_structure_electronic_state_explicitly:charge"]
    assert local_inference(dict(opts, charge=0))["blockers"] == ["structure_electronic_state_conflict:charge"]
    assert local_inference(dict(opts, charge=1))["blockers"] == [
        "periodic_worker_cannot_condition_on_charge_spin_or_field",
    ]
    edited.info["charge"] = 0
    write(path, [neutral, edited])
    assert local_inference(dict(opts, charge=0))["status"] == "preview"


def test_preview_rejects_source_replacement_during_window_read(local_models, monkeypatch):
    import chem_compute_ml.local_runtime as runtime
    from ase import Atoms
    from ase.io import write

    path = local_models / "changed.extxyz"
    atoms = Atoms("Cu", cell=[5, 5, 5], pbc=True)
    write(path, atoms)
    read_frames = runtime._read_frames

    def replace_before_parse(*args):
        edited = atoms.copy()
        edited.positions[0, 0] = 0.1
        replacement = path.with_name("replacement.extxyz")
        write(replacement, edited)
        replacement.replace(path)
        return read_frames(*args)

    monkeypatch.setattr(runtime, "_read_frames", replace_before_parse)
    result = local_inference(dict(structure=str(path), weight_ref="chgnet-0.3.0", dry_run=True))
    assert result["blockers"] == ["local_inference_inputs_changed"]


def test_pending_weights_are_resumable(monkeypatch):
    import chem_compute_ml.local_runtime as runtime
    monkeypatch.setattr(runtime,"local_inference",lambda args:dict(status="partial",new_frames=0))
    out=runtime.local_score_many(dict(weight_refs=["a","b"],dry_run=False,max_new_frames=0))
    assert out["pending_weight_refs"]==["a","b"] and not out["failed_weight_refs"]
    assert out["status"]=="partial" and not out["execution_completed"]


def test_joint_budget_redistributes_unused_frames_and_preserves_pin(monkeypatch):
    from chem_compute_ml import local_runtime

    calls = []

    def infer(request):
        calls.append(request)
        return dict(status="partial", new_frames=1, reused_frames=1)

    monkeypatch.setattr(local_runtime, "local_inference", infer)
    args = dict(weight_refs=["a", "b", "c"], dry_run=False, checkpoint=True,
                max_new_frames_total=7, expected_weight_sha256={k: k * 64 for k in "abc"})
    outcome = local_runtime.local_score_many(args)
    assert [request["max_new_frames"] for request in calls] == [3, 3, 5]
    assert [request["expected_weight_sha256"] for request in calls] == [k * 64 for k in "abc"]
    assert outcome["frame_budget"] == {"limit": 7, "charged": 3, "remaining": 4}
    assert outcome["pending_weight_refs"] == ["a", "b", "c"]
    assert local_runtime.local_score_many(dict(args, checkpoint=False))["status"] == "blocked"


def test_stale_weight_pin_stops_before_model_launch(local_models, monkeypatch):
    from ase import Atoms
    from ase.io import write

    from chem_compute_ml import local_runtime

    source = local_models / "Cu.extxyz"
    write(source, Atoms("Cu", positions=[[0, 0, 0]], cell=[5, 5, 5], pbc=True))
    monkeypatch.setattr(local_runtime, "run_local_process", lambda *a, **kw: pytest.fail("loaded"))
    result = local_runtime.local_inference(dict(
        structure=str(source), weight_ref="chgnet-0.3.0", dry_run=False,
        expected_weight_sha256="0" * 64,
    ))
    assert result["blockers"] == ["selected_weight_fingerprint_mismatch"]


def test_joint_score_only_matches_identical_geometry_and_input():
    from chem_compute_ml.mlip_comparison import joint_score_agreement

    models = [
        {
            "weight_ref": ref,
            "status": "ok",
            "input_sha256": "source",
            "records": [
                {
                    "candidate_id": f"frame-{i}",
                    "geometry_sha256": "shared" if i == 0 else ref,
                    "constraints_sha256": "fixed",
                    "forces_ev_per_angstrom": [[1, 0, 0]],
                }
                for i in range(2)
            ],
        }
        for ref in ("a", "b")
    ]
    options = {"dry_run": False}
    result = joint_score_agreement(models, options)
    assert result["status"] == "partial" and result["unmatched_candidate_ids"] == ["frame-1"]
    assert result["comparisons"] == []
    assert [r["candidate_id"] for r in result["physical_agreement"]] == ["frame-0"]
    models[1]["records"][0]["constraints_sha256"] = "free"
    assert not joint_score_agreement(models, options)["physical_agreement"]
    models[1]["input_sha256"] = "replacement"
    assert joint_score_agreement(models, options)["blockers"] == [
        "joint_input_changed_between_models"
    ]


@pytest.mark.parametrize("reverse", [False, True])
def test_score_projects_oblique_plane_and_axis_together(local_models, monkeypatch, reverse):
    import chem_compute_ml.local_runtime as runtime
    import numpy as np
    from ase import Atoms
    from ase.calculators.emt import EMT
    from ase.constraints import FixAtoms, FixCartesian, FixedPlane
    from ase.io import write
    from chem_compute_ml.mlip_runtime import mlip_score_structure

    from chem_compute_ml import local_worker

    source = local_models / "planes.traj"
    frames = []
    for z in (1.8, 2.0):
        atoms = Atoms("Cu2", positions=[[0, 0, 0], [0.4, 0.3, z]], cell=[8, 8, 12], pbc=True)
        locks = [FixCartesian(1, mask=[True, False, False]), FixedPlane(1, [1, 0, 1])]
        atoms.set_constraint([FixAtoms([0]), *(locks[::-1] if reverse else locks)])
        frames.append(atoms)
    write(source, frames)

    def worker(command, **kwargs):
        result = local_worker._run_payload(json.loads(kwargs["input_text"]))
        return subprocess.CompletedProcess(command, 0, json.dumps(result), "")

    monkeypatch.setattr(local_worker, "_calculator", lambda _: (EMT(), "fixture"))
    monkeypatch.setattr(local_worker, "_package_version", lambda _: "fixture")
    monkeypatch.setattr(local_worker, "runtime_resources", lambda: {"torch_num_threads": 1})
    monkeypatch.setattr(runtime, "run_local_process", worker)
    request = dict(
        execution_site="local", structure=str(source), weight_ref="chgnet-0.3.0",
        adsorption={"adsorbate_indices": [1]}, dry_run=False, checkpoint=True,
    )
    partial = mlip_score_structure(dict(request, all_frames=True, max_new_frames=1))
    assert partial["status"] == "partial", partial
    batch = mlip_score_structure(dict(request, all_frames=True))
    assert batch["status"] == "ok", batch
    assert batch["new_frames"] == batch["reused_frames"] == 1
    for i, row in enumerate(batch["records"]):
        single = mlip_score_structure(dict(request, frame_range={"offset": i, "limit": 1}))
        assert single["reused_frames"] == 1
        assert row["candidate_id"] == single["records"][0]["candidate_id"] == f"frame-{i}"
        for key in ("energy_ev", "force_metrics", "weight_ref", "weights_sha256", "evaluated_threads"):
            assert row[key] == single["records"][0][key]
        assert row["evaluated_threads"] == 1
        raw = row["force_metrics"]["raw"]["net"]
        assert abs(raw[2]) > 0.1
        # dx = 0 and dx + dz = 0 leave only the y component.
        active = row["force_metrics"]["active"]
        np.testing.assert_allclose(active["net"], [0, raw[1], 0], atol=1e-12)
        assert active["normal"] == pytest.approx(0, abs=1e-12)
        assert row["active_force_max_ev_per_angstrom"] == pytest.approx(abs(raw[1]))


def test_relax_reuse_distinguishes_subspaces_and_frozen_score(local_models, monkeypatch):
    from ase import Atoms
    from ase.calculators.emt import EMT
    from ase.constraints import FixAtoms, FixCartesian, FixScaled
    from ase.io import write

    from chem_compute_ml import local_runtime, local_worker

    def worker(command, **kwargs):
        result = local_worker._run_payload(json.loads(kwargs["input_text"]))
        return subprocess.CompletedProcess(command, 0, json.dumps(result), "")

    monkeypatch.setattr(local_worker, "_calculator", lambda _: (EMT(), "fixture"))
    monkeypatch.setattr(local_worker, "_package_version", lambda _: "fixture")
    monkeypatch.setattr(local_worker, "runtime_resources", lambda: {})
    monkeypatch.setattr(local_runtime, "run_local_process", worker)
    source = local_models / "pair.traj"
    a = Atoms("Cu2", positions=[[1, 1, 1], [3, 1, 1]], cell=[[8, 0, 0], [4, 8, 0], [0, 0, 12]], pbc=True)
    mask = [True, False, False]
    cases = [
        ([FixAtoms(indices=[0, 1])], 0, None),
        ([], 6, False),
        ([FixAtoms(indices=[0]), FixCartesian(1, mask=mask)], 2, True),
        ([FixAtoms(indices=[0]), FixScaled(1, mask=mask)], 2, False),
    ]
    ids = set()
    for replay in (False, True):
        for i, (constraints, dof, expected) in enumerate(cases):
            a.set_constraint(constraints)
            write(source, a)
            result = local_inference(dict(
                weight_ref="chgnet-0.3.0", structure=str(source), output=str(local_models / f"{replay}-{i}.traj"),
                checkpoint=True, dry_run=False, steps=1, fmax=.05,
            ), relax=True)
            assert result["status"] == "ok" and result["reused_frames"] == int(replay)
            row, = result["records"]
            assert row["optimizer_active_dof"] == dof and row["optimizer_converged"] is expected
            assert (row["calculator_evaluations"] == 0) == replay
            if not dof:
                assert row["optimizer_reported_converged"] and row["optimizer_convergence_scope"] == "no_active_dof"
                assert row["active_force_max_ev_per_angstrom"] == 0 < row["force_max_ev_per_angstrom"]
            ids.add(row["initial_hash"])
    assert len(ids) == len(cases)
