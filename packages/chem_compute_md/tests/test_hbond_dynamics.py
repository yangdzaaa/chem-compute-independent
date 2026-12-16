import numpy as np
import pytest
from chem_compute_md.interface import analyze_frames


def trace(mask, stride=1, lag=3):
    n = len(mask)
    spec = dict(triples=[[0, 1, 2]], max_da_nm=0.3, min_angle_deg=150)
    if lag is not None:
        spec["dynamics_max_lag_frames"] = lag
    return analyze_frames(
        times_ps=10 + np.arange(n) * 0.25,
        boxes_nm=[[2] * 3] * n,
        xyz_nm=[[[0, 0, 0], [0.1, 0, 0], [0.2 if m else 0.5, 0, 0]] for m in mask],
        surface=[0],
        carbon=[1],
        nitrogen=[2],
        edges_nm=[0, 0.5],
        block_frames=1,
        stride=stride,
        hbonds=spec,
    )


def test_rebinding():
    mask = [1, 1, 0, 1, 1, 0, 1, 1]
    result = trace(mask, stride=2)
    d = result["hydrogen_bonds"][0]["dynamics"]
    assert d["occupied_origins"] == [6, 5, 4, 4]
    assert d["continuous_survival"] == pytest.approx([1, 3 / 5, 0, 0])
    assert d["intermittent_correlation"] == pytest.approx([1, 3 / 5, 0.5, 1])
    assert d["complete_events"] == 1
    assert d["mean_complete_residence_ps"] == 0.5
    assert d["left_censored"] and d["right_censored"]
    assert d["rebindings"] == 2
    assert result["hydrogen_dynamics"]["lag_ps"] == [0, 0.25, 0.5, 0.75]
    assert "dynamics" not in trace(mask, lag=None)["hydrogen_bonds"][0]


def test_library():
    ac = pytest.importorskip("MDAnalysis.lib.correlations").autocorrelation
    mask = [1, 1, 0, 1, 1, 0, 1, 1]
    _, survival, _ = ac([{1} if m else set() for m in mask], tau_max=3)
    assert trace(mask)["hydrogen_bonds"][0]["dynamics"]["continuous_survival"] == pytest.approx(
        survival
    )


def test_network_counts_builds_each_sampled_pattern_once(monkeypatch):
    import networkx as nx
    from chem_compute_md.hbond_dynamics import network_counts

    graph = nx.Graph
    count = 0

    def create(*args, **kwargs):
        nonlocal count
        count += 1
        return graph(*args, **kwargs)

    monkeypatch.setattr(nx, "Graph", create)
    graph_sizes = network_counts(
        {
            (0, 1): np.tile([0, 1, 1, 1], 1000),
            (1, 2): np.tile([0, 0, 1, 1], 1000),
            (3, 4): np.tile([0, 1, 0, 0], 1000),
        },
        4000,
    )
    assert count == 2
    np.testing.assert_array_equal(graph_sizes, np.tile([[0, 0], [2, 2], [2, 3], [2, 3]], (1000, 1)))


def test_independent_replicas():
    from chem_compute_md.hbond_dynamics import combine

    first = trace([0, 1, 0, 0, 0, 0])
    second = trace([0, 1, 1, 1, 0, 0])
    absent = trace([0] * 6)
    summary = combine([first, second, absent])["triples"][0]
    assert summary["mean_complete_residence_ps"] == dict(
        mean=0.5, sem=0.25, contributing_replicas=2
    )
    assert summary["continuous_survival"][2]["mean"] == pytest.approx(1 / 6)
    second["hydrogen_dynamics"]["lag_ps"] = [0, 1, 2, 3]
    assert combine([first, second])["per_replica_only"]


@pytest.mark.parametrize("present", [False, True])
def test_censoring(present):
    d = trace([present] * 6)["hydrogen_bonds"][0]["dynamics"]
    assert d["events"] == int(present)
    assert d["mean_complete_residence_ps"] is None
    assert d["continuous_survival"] == [1 if present else None] * 4
    assert d["longest_observed_span_ps"] == (1.25 if present else None)


def test_censored_residence_uses_only_observed_entries():
    from chem_compute_md.hbond_dynamics import dynamics

    times = np.array([0, 1, 2, 3, 4, 5, 8], dtype=float)
    mask = np.array([True, False, True, False, False, True, True])
    row = dynamics(mask, times, limit=1, tick=1)
    estimate = row["residence_survival"]
    assert row["left_censored"] is True
    assert row["mean_complete_residence_ps"] == 1
    assert estimate["entry_events"] == 2
    assert estimate["known_entry_right_censored"] == 1
    assert estimate["horizon_ps"] == 3
    assert estimate["restricted_mean_ps"] == 2
    assert estimate["survival_at_horizon"] == 0.5


def test_irregular_residence_resolution_and_entry_block_error():
    from chem_compute_md.hbond_dynamics import dynamics

    times = np.array([0, 1, 3, 4, 5, 6, 7, 11, 12, 14, 15, 16])
    present = np.array([1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1], dtype=bool)
    result = dynamics(present, times, 4, tick=1, block_frames=3)
    assert result["mean_complete_residence_ps"] == pytest.approx(5 / 3)
    assert result["mean_complete_residence_bounds_ps"] == pytest.approx([1 / 3, 3])
    assert result["entry_blocks"] == 3
    assert result["residence_jackknife_sem_ps"] > 0
    assert result["left_censored"] and result["right_censored"]
    assert result["time_occupancy"] == pytest.approx(6 / 16)


def test_survival_interval_matches_scipy_with_tied_censoring():
    from chem_compute_md.time_statistics import survival_from_follow_up
    from scipy.stats import CensoredData, ecdf

    result = survival_from_follow_up([1.0, 3.0], [1.0, 4.0, 5.0], counts=[2, 1])
    expected = ecdf(CensoredData(uncensored=[1.0, 1.0, 3.0], right=[1.0, 4.0, 5.0]))
    bounds = expected.sf.confidence_interval(method="log-log")
    assert result["survival_at_horizon_ci95"] == pytest.approx(
        [bounds.low.probabilities[-1], bounds.high.probabilities[-1]]
    )
    assert survival_from_follow_up([1.0], [])["survival_at_horizon_ci95"] is None
    assert survival_from_follow_up([], [2.0])["survival_at_horizon_ci95"] is None


def test_common_residence_horizon_uses_observed_follow_up():
    from chem_compute_md.time_statistics import survival_from_follow_up
    from scipy.stats import CensoredData, ecdf

    estimated = survival_from_follow_up(
        [1.0, 2.0, 5.0], [1.0, 4.0, 6.0], counts=[2, 1, 3], horizon_ps=4
    )
    expected = ecdf(CensoredData(uncensored=[1.0, 1.0, 2.0], right=[1.0] + [4.0] * 5)).sf
    assert estimated["survival_at_horizon"] == pytest.approx(expected.probabilities[-1])
    assert estimated["restricted_mean_ps"] == pytest.approx(
        np.diff(expected.quantiles, prepend=0) @ np.r_[1, expected.probabilities[:-1]]
    )
    assert estimated["observed_follow_up_limit_ps"] == 6
    assert estimated["administratively_censored"] == 4
    missing = survival_from_follow_up([1.0], [3.0], horizon_ps=4)
    assert missing["restricted_mean_ps"] is None
    assert missing["status"] == "insufficient_follow_up"
