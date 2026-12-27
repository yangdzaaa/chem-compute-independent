"""Check that moving an OpenMM window preserves its scientific identity."""

import hashlib
from pathlib import Path

import pytest
from chem_compute_md.trajectory_sources import distance_windows
from packages.chem_compute_md.tests.test_md_sampling_evidence import _pair, _window


def test_topology_pin_is_checked_before_decoding_a_window(tmp_path):
    top = _pair(tmp_path)
    window = _window(tmp_path)
    window["openmm_source"] = {
        "atom_order_sha256": "a" * 64,
        "ensemble_sha256": "b" * 64,
        "window_sha256": "c" * 64,
    }
    with pytest.raises(ValueError, match="atom order"):
        distance_windows([window], top, [0, 1], [0.3, 0.7])


def test_unpinned_external_trr_does_not_claim_openmm_source_verification(tmp_path):
    top = _pair(tmp_path)
    _, (source,) = distance_windows([_window(tmp_path)], top, [0, 1], [0.3, 0.7])
    assert not source["openmm_source_checked"]
    assert source["topology_sha256"] == hashlib.sha256(Path(top).read_bytes()).hexdigest()


def test_bound_openmm_window_checks_restraint_and_model_without_pinning_gro_positions(tmp_path):
    from chem_compute_md.trajectory_sources import umbrella_atom_order, umbrella_window_digest

    top = Path(_pair(tmp_path))
    window = _window(tmp_path) | dict(temperature_k=300, distance_pair=[0, 1])
    hashes = [
        hashlib.sha256(Path(p).read_bytes()).hexdigest()
        for p in [window["path"], *window["continuations"]]
    ]
    model = "d" * 64
    order = umbrella_atom_order(top)
    with pytest.raises(ValueError, match="GRO topology changed"):
        umbrella_atom_order(top, "0" * 64)
    with pytest.raises(ValueError, match="restrained pair and temperature"):
        umbrella_window_digest({}, hashes, order, model)
    identity = dict(
        atom_order_sha256=order,
        ensemble_sha256=model,
        window_sha256=umbrella_window_digest(window, hashes, order, model),
    )
    spec = window | dict(openmm_source=identity, segment_sha256=hashes)
    for invalid in (0, True, -1, 2**31):
        with pytest.raises(ValueError, match="invalid OpenMM seed"):
            umbrella_window_digest(
                spec | dict(openmm_source=identity | dict(seed=invalid)), hashes, order, model
            )
    original = top.read_text()
    top.write_text(original.replace("0.100", "0.050", 1))
    _, (source,) = distance_windows([spec], str(top), [1, 0], [0.3, 0.7])
    assert source["openmm_source_checked"]
    # Losing the step clock changes how a sub-float32 cutoff selects endpoints.
    tight = [0.300000001, 0.699999999]
    _, (clipped,) = distance_windows([spec], str(top), [0, 1], tight)
    assert clipped["selected_step_range"] == [3, 5]
    for field in ("step_clock", "step_interval", "expected_last_step"):
        incomplete = spec.copy()
        incomplete.pop(field)
        with pytest.raises(ValueError, match="sampling clock"):
            distance_windows([incomplete], str(top), [0, 1], tight)
    changed = spec | dict(step_clock=spec["step_clock"] | dict(origin_ps=0.100000002))
    with pytest.raises(ValueError, match="sampling clock"):
        distance_windows([changed], str(top), [0, 1], tight)
    for change in (dict(center=0.41), dict(k=101), dict(temperature_k=301)):
        with pytest.raises(ValueError, match="restraint or segment"):
            distance_windows([spec | change], str(top), [0, 1], [0.3, 0.7])
    other = spec | dict(openmm_source=identity | dict(ensemble_sha256="e" * 64))
    with pytest.raises(ValueError, match="ensemble"):
        distance_windows([spec, other], str(top), [0, 1], [0.3, 0.7])
    top.write_text(original.replace(" AR ", " HE ", 1))
    with pytest.raises(ValueError, match="atom order"):
        distance_windows([spec], str(top), [0, 1], [0.3, 0.7])
    top.write_text("truncated\n2\n    1AR\n")
    with pytest.raises(ValueError, match="incomplete GRO atom identifiers"):
        distance_windows([spec], str(top), [0, 1], [0.3, 0.7])


def test_amber_order_uses_the_parameter_file(tmp_path):
    from chem_compute_md.trajectory_sources import umbrella_atom_order

    prmtop = tmp_path / "molecule.parm7"
    data = b"%FLAG ATOM_NAME\n%FORMAT(20a4)\nH1  O   H2  \n"
    prmtop.write_bytes(data)
    assert umbrella_atom_order(prmtop) == hashlib.sha256(data).hexdigest()
