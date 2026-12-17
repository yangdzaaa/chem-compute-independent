import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event

import pytest
from chem_compute_campaign.lattice_kmc_model import Model, compile_model, digest
from chem_compute_campaign.lattice_kmc_observables import Layout
from chem_compute_campaign.lattice_kmc_protocol import StagedRates
from chem_compute_campaign.lattice_kmc_sampling import Sampling

from chem_compute_campaign import lattice_kmc_backends as backends
from chem_compute_campaign import lattice_kmc_native as native


def test_native_build_joins_concurrent_read_and_rebuilds_after_failure(tmp_path, monkeypatch):
    entered, finish = Event(), Event()
    builds = []
    artifact = native.BuildArtifact((("kmc_settings.py", b"fixture"),), "fixture-digest")
    key = "test-deduplication"

    def compile_fixture(command, work, deadline):
        builds.append(work)
        if len(builds) == 1:
            raise ValueError("fixture_build_failed")
        entered.set()
        assert finish.wait(5)
        artifact.restore(work / "build")
        return artifact

    monkeypatch.setattr(native, "_compiled_artifact", compile_fixture)
    roots = [tmp_path / str(i) for i in range(4)]
    for root in roots:
        root.mkdir()
    deadline = time.monotonic() + 10
    with pytest.raises(ValueError, match="fixture_build_failed"):
        native._get_build(key, "kmos", roots[0], deadline)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            cold = pool.submit(native._get_build, key, "kmos", roots[1], deadline)
            assert entered.wait(5)
            with pytest.raises(ValueError, match="lattice_native_build_wait_timeout"):
                native._get_build(key, "kmos", roots[2], time.monotonic() + 0.01)
            waiting = pool.submit(native._get_build, key, "kmos", roots[3], deadline)
            finish.set()
            assert cold.result(timeout=5)[2] is False
            assert waiting.result(timeout=5)[2] is True
        assert (roots[3] / "build" / "kmc_settings.py").read_bytes() == b"fixture"
        assert builds == roots[:2]
    finally:
        finish.set()
        native._drop_build(key, native._BUILDS.get(key))


@pytest.mark.parametrize("event", [[0.1, True], [float("inf"), 0], [0.1, 0, 0]])
def test_native_trace_rejects_malformed_worker_readback(tmp_path, event):
    result = tmp_path / "trajectory.json"
    result.write_text(json.dumps([
        {"events": [event], "crossing": None, "reason": "absorbed", "state": ["s0000"]}
    ]))
    with pytest.raises(ValueError, match="lattice_native_trajectory_invalid"):
        native._read_traces(result)


@pytest.fixture
def read_staged_trace():
    model = Model.model_validate({
        "lattice": {
            "mode": "explicit", "source": "synthetic",
            "sites": [{"id": "a", "site_type": "A", "initial": "*"}],
        },
        "site_types": {"A": ["*", "C"]},
        "rules": [{
            "id": "toggle", "roles": [{"site_type": "A", "before": "*", "after": "C"}],
            "rate": {
                "mode": "supplied", "forward_s_inv": 1.0, "reverse_s_inv": 1.0,
                "unit": "s^-1", "source": "synthetic", "evidence_kind": "synthetic",
            },
        }],
        "seeds": [1], "equilibration_s": 0.0, "end_time_s": 2.0,
    })
    compiled = compile_model(model)
    [rate] = compiled.rates
    protocol = StagedRates((1.0,), ([rate], [replace(rate, forward=1.5, reverse=0.5)]))
    names, catalog, _ = native._catalog(model, compiled, None, protocol)

    def read(trace, *, prefix=None, horizon=2.0, budget=2):
        trace = native.NativeTrace.model_validate(trace)
        return native._read_trace(
            trace, prefix, horizon, budget, names, catalog, compiled,
            Sampling.build(model), Layout.build(model, compiled), 1, ({},), protocol,
        )

    return read


@pytest.mark.parametrize(("trace", "error"), [
    (
        {"events": [(1.0, 0)], "crossing": (2.5, 1), "reason": "horizon",
         "state": ["s0000"], "switches": [(1.0, ["s0000"])]},
        "lattice_native_invalid_event_time",
    ),
    (
        {"events": [(0.5, 0)], "crossing": (1.5, 1), "reason": "event_budget",
         "state": ["s0000"], "switches": []},
        "lattice_native_stage_switch_mismatch",
    ),
    (
        {"events": [(0.5, 0)], "crossing": (2.5, 1), "reason": "horizon",
         "state": ["s0000"], "switches": [(1.0, ["s0000"])]},
        "lattice_native_stage_state_readback_mismatch",
    ),
])
def test_staged_readback_rejects_invalid_boundary(read_staged_trace, trace, error):
    with pytest.raises(ValueError, match=error):
        read_staged_trace(trace, budget=1)
    valid = {
        "events": [(0.5, 0)], "crossing": (1.5, 1), "reason": "event_budget",
        "state": ["s0000"], "switches": [(1.0, ["s0001"])],
    }
    _, metadata, prefix, _ = read_staged_trace(valid, budget=1)
    assert prefix["time_s"] == metadata["trajectory_time_s"] == 1.0
    assert metadata["stage_switches"][0]["events_total"] == 1


def test_native_prefix_cannot_advance_past_lookahead(read_staged_trace):
    prefix = native.NativePrefix(events=1, time_s=0.8, trace_sha256=digest([(0.5, 0)]))
    trace = {
        "events": [(0.5, 0)], "crossing": (0.7, 1), "reason": "event_budget",
        "state": ["s0000"], "switches": [],
    }
    with pytest.raises(ValueError, match="lattice_native_checkpoint_replay_mismatch"):
        read_staged_trace(trace, prefix=prefix, budget=1)


def test_zacros_probe_never_starts_detected_binary_or_infers_entitlement(monkeypatch):
    monkeypatch.setattr(
        backends, "_candidate_command",
        lambda name, _environ: "/fixture/zacros" if name == "zacros" else None,
    )

    def no_version(_path):
        pytest.fail("A restricted binary was started")

    monkeypatch.setattr(backends, "_command_version", no_version)
    result = {row["id"]: row for row in backends.probe_backends()["backends"]}
    assert result["zacros"]["installation_evidence"] == "detected"
    assert result["zacros"]["runtime_status"] == "unknown"
    assert result["zacros"]["license_evidence"]["local_entitlement"] == "unknown"
    assert result["kmclib"]["runtime_status"] == "unknown"
    assert result["kmclib"]["license_evidence"]["upstream_license"] == "GPL-3.0"
