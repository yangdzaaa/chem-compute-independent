import json
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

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
