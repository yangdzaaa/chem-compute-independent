"""Boundary clocks and local error reporting in spatial kinetics."""
import math
import sys
import time
from copy import deepcopy

import pytest
from _mcp_test_helpers import skill_example
from chem_compute_campaign.lattice_kmc import _anchor, _prepare
from chem_compute_campaign.lattice_kmc_model import canonical_json, digest
from chem_compute_campaign.lattice_kmc_native import _stage
from test_kinetic_replay_boundaries import example
from test_kinetic_replay_boundaries import invoke as invoke
from test_kinetic_replay_boundaries import run as run


def test_single_event_time_matches_first_hit_after_checkpoint_readback(run):
    handoff = example("spatial_adsorption")
    paused = run(handoff, status="partial")
    original = paused["checkpoint"]
    handoff["options"].update(event_budget=3000, include_checkpoint=True)
    for kind, reason in (
        ("clock", "lattice_checkpoint_first_hit_mismatch"),
        ("block", "lattice_checkpoint_last_event_missing"),
        ("seed", "lattice_checkpoint_replica_mismatch"),
        ("future", "invalid_lattice_checkpoint_time"),
        ("counts", "invalid_lattice_checkpoint_observables"),
        ("inventory", "invalid_lattice_checkpoint_inventory"),
        ("rng", "invalid_lattice_checkpoint_rng"),
    ):
        cp = deepcopy(original)
        replica = cp["replicas"][0]
        assert replica["event_count"] == 1
        if kind == "clock":
            for times in replica["first_hits"]:
                if times[0] is not None:
                    assert times[0] == replica["last_event_time_s"]
                    times[0] *= 0.25
        elif kind == "block":
            # Move the last event onto the next block boundary, leaving the
            # only event count in the preceding half-open interval.
            doc = handoff["document"]
            switch = doc["end_time_s"] / doc["production_blocks"]
            replica["time_s"] = replica["last_event_time_s"] = switch
            replica["first_hits"][1][0] = switch
            for index in (1, 2):
                replica["residence"][index][0] = switch * len(replica["state"])
        elif kind == "seed":
            replica["seed"] += 1
        elif kind == "future":
            replica["last_event_time_s"] += 1
        elif kind == "counts":
            replica["counts"][1][0] += 1
        elif kind == "inventory":
            replica["inventory"] = {"foreign": 1.0}
        else:
            replica["rng_increment"] = "0" * 31
        cp.pop("payload_sha256")
        cp["payload_sha256"] = digest(cp)
        run(handoff | {"checkpoint": cp}, reason)
    resumed = run(handoff | {"checkpoint": original})
    direct = run(handoff)
    assert resumed["checkpoint"] == direct["checkpoint"]
    assert resumed["windows"] == direct["windows"]


def test_switch_clock_agrees_with_general_checkpoint_anchor():
    args = skill_example(
        "chem-reaction-kinetics", "chem_compute_campaign_plan_followups",
        case="spatial_potential_protocol",
    )
    doc = args["task"]["handoff"]["document"]
    protocol = _prepare(canonical_json(doc))[-1]
    t = protocol.boundaries[0]
    before = math.nextafter(t, 0)
    for later, event, expected in [
        (before, t / 4, t / 4), (t, before, t), (t + 0.02, t + 0.01, t + 0.01),
    ]:
        assert protocol.anchor(later, event) == expected
        assert _anchor(protocol.boundaries, later, event) == expected


def test_failed_native_stage_keeps_bounded_diagnostics_and_can_restart(tmp_path):
    command = [sys.executable, "-I", "-c"]
    with pytest.raises(ValueError, match="lattice_native_compile_failed:3:") as error:
        _stage([*command, "print('prefix' + 'x'*900);print('bad input');raise SystemExit(3)"],
               tmp_path, "compile", time.monotonic() + 10)
    assert str(error.value).endswith("bad input")
    assert "prefix" not in str(error.value)
    assert len(str(error.value)) < 820
    with pytest.raises(ValueError, match="lattice_native_compile_timeout"):
        _stage([*command, "raise SystemExit(2)"], tmp_path, "compile", time.monotonic() - 1)
    _stage([*command, "print('complete')"], tmp_path, "compile", time.monotonic() + 10)
    assert (tmp_path / "compile.log").read_text().strip() == "complete"
