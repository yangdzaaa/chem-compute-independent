"""Public trajectory APIs must leave a verified prefix reusable after failed requests."""

from pathlib import Path

import pytest
from chem_compute_md.interface import analyze_segments
from packages.chem_compute_md.tests.test_long_interface import series as series


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"stride": 2, "surface_motion": True}, "surface_motion"),
        ({"elapsed_rdf": True}, "elapsed_rdf"),
        ({"elapsed_window_ps": [0, 1], "elapsed_windows_ps": [[0, 1]]}, "single elapsed_window"),
        ({"elapsed_windows_ps": [[0, 1]]}, "explicit time grid"),
        ({"joint_contact_nm": 0.3}, "joint_contact_nm"),
        ({"stream_joint_residence": True}, "stream_joint_residence"),
        ({"observable_segment_page": {"offset": 0, "limit": 1}}, "observable_segment_page"),
        ({"charge_segment_page": {"offset": 0, "limit": 1}}, "charge_segment_page"),
        ({"residence_event_page": {"offset": 0, "limit": 1}}, "residence_event_page"),
        ({"residence_events": {"kind": "joint", "index": 0}}, "outside the enabled observable"),
        ({"residence_horizon_ps": 1}, "residence_horizon_ps"),
        ({"joint_blocks": True}, "streamed joint exposure"),
        ({"sampling_tick_ps": 0.25, "max_interval_ps": 0.125}, "irregular density"),
        ({"carbon": [0]}, "density selections"),
        ({"msd_directional": {"drift_atoms": [0]}}, "msd_directional"),
        (
            {"msd_directional": {"drift_atoms": [1]}, "msd_block_max_lag_frames": 1},
            "drift reference",
        ),
        ({"msd_directional": {"fit_ps": [1, 0]}, "msd_block_max_lag_frames": 1}, "fit_ps"),
        ({"msd_block_max_lag_frames": 2}, "block MSD"),
    ],
)
def test_incompatible_stream_analysis_cannot_consume_or_change_checkpoint(series, change, reason):
    args, write = series
    left = write("start.trr", range(4))
    paths = [left, write("next.trr", range(3, 8))]
    opts = args | dict(detail="density", step_interval=20)
    first = analyze_segments([left], **opts)
    resume = first["resume_state"]
    with pytest.raises(ValueError, match=reason):
        analyze_segments(paths, resume_state=resume, **(opts | change))
    result = analyze_segments(paths, resume_state=resume, **opts)
    assert result["duplicates_removed"] == 1
    assert result["C"]["mol_L"] == pytest.approx(analyze_segments(paths, **args)["C"]["mol_L"])


@pytest.mark.parametrize("suffix", ["xtc", "trr"])
def test_restart_truncated_inside_overlap_then_repaired(series, suffix):
    args, write = series
    head = write("start." + suffix, range(6))
    tail = Path(write("tail." + suffix, range(3, 8)))
    opts = args | dict(detail="density", growing=True, step_interval=20)
    resume = analyze_segments([head], **opts)["resume_state"]
    payload = tail.read_bytes()
    tail.write_bytes(payload[: len(payload) * 2 // 5 - 1])
    with pytest.raises(ValueError, match="truncated restart overlap"):
        analyze_segments([head, str(tail)], resume_state=resume, **opts)
    tail.write_bytes(payload)
    recovered = analyze_segments([head, str(tail)], resume_state=resume, **opts)
    assert recovered["duplicates_removed"] == 3
    assert recovered["recovery"]["overlap_fingerprint_frames"] == 3
    assert recovered["pending_bytes"] == 0
    assert recovered["C"]["mol_L"] == pytest.approx(
        analyze_segments([head, str(tail)], **args)["C"]["mol_L"]
    )
