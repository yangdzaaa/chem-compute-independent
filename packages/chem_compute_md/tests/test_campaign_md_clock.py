"""Retain time and input identity when reusing a strided trajectory."""

import hashlib
import json
from pathlib import Path

import pytest
from chem_compute_campaign.md_profile import Analysis, checked_runs
from chem_compute_md.interface import analyze_segments
from packages.chem_compute_md.tests.test_long_interface import series as series


@pytest.fixture
def profile(series):
    args, write = series
    path = write("frames.trr", range(10))
    args = args | dict(
        discard_ps=0.5,
        stride=1,
        step_clock=dict(first_step=0, dt_ps=0.0125, origin_ps=0, max_step_gap=20),
        joint_blocks=True,
    )
    result = analyze_segments([path], **args)
    return dict(
        result=dict(status="ok", **result),
        paths=[path],
        topology=args["topology"],
        symbols=["Au", "C", "N", "O"],
        particle_ids=[1, 2, 3, 4],
        surface=[0],
        carbon=[1],
        nitrogen=[2],
        sampling_ref="every frame after discard",
        temperature_k=300,
    )


def test_discard_and_stride_count_raw_saves_not_retained_frames(series, profile):
    args, write = series
    path = write("long.trr", range(18))
    args.update(
        discard_ps=0.5,
        stride=2,
        step_clock=profile["result"]["validated_step_clock"],
        extract=list(range(8)),
    )
    result = analyze_segments([path], **args)
    source = profile | dict(paths=[path], result=dict(status="ok", **result))
    assert [s["step"] for s in result["snapshots"]] == list(range(40, 360, 40))
    Analysis.model_validate(source).checked()
    result["snapshots"][3]["step"] += 1
    with pytest.raises(ValueError, match="XDR_step_clock_mismatch"):
        Analysis.model_validate(source).checked()


def test_joint_report_needs_its_own_clock_even_without_snapshots(profile):
    result = profile["result"]
    assert result["time_ps"][0] == 0.5 and not result.get("snapshots")
    runs, source = checked_runs(profile)
    assert source["input_identity_checked"] and not source["snapshot_checked"]
    assert runs[0].result.frames == 8
    row = result["joint_blocks"]["blocks"][1]
    row["last_step"] -= 1
    with pytest.raises(ValueError, match="XDR_step_clock_mismatch"):
        checked_runs(profile)
    row["last_step"] += 1
    profile["input_sha256"] = {}
    with pytest.raises(ValueError, match="joint_block_input_hash_mismatch"):
        checked_runs(profile)


def test_profile_digest_preserves_legacy_inputs_but_binds_declared_clock(profile):
    profile["result"].pop("validated_step_clock")
    md = Analysis.model_validate(profile)
    prior = md.result.model_dump(exclude={"validated_step_clock", "lammps_ids"})
    baseline = hashlib.sha256(json.dumps(prior, sort_keys=True).encode()).hexdigest()
    assert md.provenance()["profile_sha256"] == baseline
    profile["result"]["validated_step_clock"] = dict(dt_ps=0.0125, origin_ps=0, max_step_gap=20)
    assert Analysis.model_validate(profile).provenance()["profile_sha256"] != baseline


def test_missing_or_replaced_files_are_not_bound_by_the_joint_summary(profile):
    joint = profile["result"]["joint_blocks"]
    original = joint["segments"]
    joint["segments"] = []
    with pytest.raises(ValueError, match="joint_block_sources_incomplete"):
        checked_runs(profile)
    joint["segments"] = original
    path = Path(profile["paths"][0])
    data = path.read_bytes()
    path.write_bytes(data[:-1])
    with pytest.raises(ValueError, match="joint_block_source_identity_mismatch"):
        checked_runs(profile)
    path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(ValueError, match="changed_or_duplicated_md_input"):
        checked_runs(profile)
    path.write_bytes(data)
    assert checked_runs(profile)[1]["input_identity_checked"]
