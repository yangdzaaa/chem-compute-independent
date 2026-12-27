from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest

from chem_compute_ml import local_worker


def _module(monkeypatch, name, **attributes):
    module = ModuleType(name)
    module.__dict__.update(attributes)
    monkeypatch.setitem(sys.modules, name, module)
    return module


@pytest.fixture
def worker_runtime(monkeypatch):
    thread_counts = []
    _module(monkeypatch, "torch", set_num_threads=thread_counts.append)
    monkeypatch.delenv("CHEM_MLIP_THREADS", raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    distributions = []

    def version(distribution):
        distributions.append(distribution)
        return "fixture-version"

    monkeypatch.setattr(local_worker.importlib.metadata, "version", version)
    return thread_counts, distributions


@pytest.mark.parametrize("variant", ["generic", "mp", "off", "omol", "polar"])
def test_mace_worker_imports_calculators_without_parent_reexport(
    monkeypatch, worker_runtime, variant
):
    parent = _module(monkeypatch, "mace", __path__=[])
    calculator = SimpleNamespace(head="fixture-head")
    calls = []

    def factory(name):
        def create(**kwargs):
            calls.append((name, kwargs))
            return calculator

        return create

    _module(
        monkeypatch,
        "mace.calculators",
        **{name: factory(name) for name in (
            "MACECalculator", "mace_mp", "mace_off", "mace_omol", "mace_polar"
        )},
    )
    assert not hasattr(parent, "calculators")

    result, package_version = local_worker._calculator({
        "model_id": "mace", "weights_path": "/fixture/mace.model", "device": "cpu",
        "dtype": "float64", "variant": variant, "head": "fixture-head",
    })

    assert result is calculator
    assert package_version == "fixture-version"
    expected_name = "MACECalculator" if variant == "generic" else "mace_" + variant
    expected_weights = (
        {"model_paths": ["/fixture/mace.model"]}
        if variant == "generic" else {"model": "/fixture/mace.model"}
    )
    assert calls == [(expected_name, {
        **expected_weights, "device": "cpu", "default_dtype": "float64", "head": "fixture-head",
    })]
    assert worker_runtime == ([3], ["mace-torch"])


@pytest.mark.parametrize("family", ["mace", "sevennet"])
def test_requested_head_or_modal_cannot_be_silently_changed(monkeypatch, worker_runtime, family):
    # MACE can fall back to its last head. SevenNet can ignore a modal on
    # single-modal checkpoints. The receipt must not claim either request.
    _module(monkeypatch, "mace.calculators", MACECalculator=lambda **kw: SimpleNamespace(head="other"))
    _module(monkeypatch, "sevenn.calculator", SevenNetCalculator=lambda **kw: SimpleNamespace(modal=None))
    with pytest.raises(ValueError, match="local_mlip_loaded_selection_mismatch"):
        local_worker._calculator(dict(
            model_id=family, weights_path="/fixture/weights", device="cpu", head="wanted", model_modal="PBE",
        ))


@pytest.mark.parametrize("variant", ["orb_v3", "orbmol"])
def test_orb_worker_imports_nested_modules_without_parent_reexports(
    monkeypatch, worker_runtime, variant
):
    parent = _module(monkeypatch, "orb_models", __path__=[])
    forcefield = _module(monkeypatch, "orb_models.forcefield", __path__=[])
    inference = _module(monkeypatch, "orb_models.forcefield.inference", __path__=[])
    model, adapter, calculator = object(), object(), object()
    loads, constructors = [], []

    def loader(name):
        def load(**kwargs):
            loads.append((name, kwargs))
            return model, adapter

        return load

    _module(
        monkeypatch, "orb_models.forcefield.pretrained",
        orb_v3_conservative_inf_omat=loader("orb_v3"), orbmol_v2=loader("orbmol"),
    )

    def create(**kwargs):
        constructors.append(kwargs)
        return calculator

    _module(monkeypatch, "orb_models.forcefield.inference.calculator", ORBCalculator=create)
    assert not hasattr(parent, "forcefield")
    assert not hasattr(forcefield, "pretrained")
    assert not hasattr(inference, "calculator")

    result, package_version = local_worker._calculator({
        "model_id": "orb", "weights_path": "/fixture/orb.ckpt", "device": "cpu",
        "dtype": "float32", "variant": variant,
    })

    assert result is calculator
    assert package_version == "fixture-version"
    assert loads == [(variant, {
        "weights_path": "/fixture/orb.ckpt", "device": "cpu", "precision": "float32",
        "compile": False,
    })]
    assert constructors == [{
        "model": model, "atoms_adapter": adapter, "device": "cpu", "edge_method": "knn_scipy",
    }]
    assert worker_runtime == ([3], ["orb-models"])


@pytest.mark.parametrize(
    ("model_id", "distribution"),
    [("nequip", "nequip"), ("allegro", "nequip-allegro")],
)
def test_deployed_nequip_family_uses_explicit_species_and_units(
    monkeypatch, worker_runtime, model_id, distribution
):
    parent = _module(monkeypatch, "nequip", __path__=[])
    calculator = type("FakeCalculator", (), {})()
    calls = []

    class Loader:
        def __new__(cls, **kwargs):
            calls.append(kwargs)
            return calculator

    _module(monkeypatch, "nequip.ase", NequIPCalculator=Loader)
    _module(
        monkeypatch, "nequip.scripts.deploy", TYPE_NAMES_KEY="type_names", R_MAX_KEY="r_max",
        load_deployed_model=lambda **kwargs: ("model", {"type_names": "Si O", "r_max": "4.5"}),
    )
    _module(monkeypatch, "nequip.data.transforms", TypeMapper=lambda **kwargs: kwargs)
    assert not hasattr(parent, "ase")

    result, package_version = local_worker._calculator({
        "model_id": model_id,
        "weights_path": "/fixture/deployed.pth",
        "device": "cpu",
        "species_to_type_name": {"Si": "Si", "O": "O"},
        "energy_units_to_eV": 2.0,
        "length_units_to_A": 1.0,
    })

    assert result is calculator
    assert package_version == "fixture-version"
    assert result._chem_compute_deployment["type_names"] == ["Si", "O"]
    assert calls == [{
        "model": "model",
        "device": "cpu",
        "r_max": 4.5,
        "transform": {
            "chemical_symbol_to_type": {"Si": 0, "O": 1}, "type_names": ["Si", "O"],
        },
        "energy_units_to_eV": 2.0,
        "length_units_to_A": 1.0,
    }]
    assert worker_runtime == ([3], [distribution])


def test_deployed_nequip_family_rejects_implicit_species_mapping(monkeypatch, worker_runtime):
    _module(monkeypatch, "nequip", __path__=[])
    with pytest.raises(ValueError, match="local_mlip_species_mapping_required"):
        local_worker._calculator({
            "model_id": "nequip",
            "weights_path": "/fixture/deployed.pth",
            "device": "cpu",
        })


@pytest.mark.parametrize(
    ("device", "message"),
    [("cuda", "local_mlip_cuda_device_unavailable"), ("mps", "local_mlip_mps_device_unavailable")],
)
def test_unavailable_accelerator_fails_without_cpu_fallback(
    monkeypatch, worker_runtime, device, message
):
    torch = _module(
        monkeypatch, "torch", set_num_threads=lambda _: None,
        cuda=type("Cuda", (), {"is_available": staticmethod(lambda: False)})(),
        backends=type("Backends", (), {
            "mps": type("Mps", (), {"is_available": staticmethod(lambda: False)})(),
        })(),
    )
    with pytest.raises(RuntimeError, match=message):
        local_worker._calculator({
            "model_id": "nequip", "weights_path": "/fixture/model.pth",
            "device": device, "threads": 1,
        })
    assert torch
