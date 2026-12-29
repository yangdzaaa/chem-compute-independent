"""Independent grids can agree while early and late samples disagree."""

import math

import pytest
from chem_compute_md.bias import profile

RT = 300 * 0.00831446261815324


def grid(first, second):
    # Harmonic bias at the opposite bin center halves its Boltzmann factor.
    def occupied(left):
        return [0.5] * left + [1.5] * (35 - left)

    return [
        dict(center=center, k=2 * RT * math.log(2), samples=occupied(a) + occupied(b))
        for center, a, b in zip((0.5, 1.5), first, second, strict=True)
    ]


@pytest.mark.parametrize("estimator", ["wham", "mbar"])
def test_identical_pooled_grids_hide_opposite_drift(estimator):
    # Inverted unbiased odds of 3:1 and 1:3 in two equal blocks.
    a, b = (30, 21), (14, 5)
    result = profile(
        edges=[0, 1, 2],
        temperature_k=300,
        reference_bin=0,
        blocks=2,
        windows=grid(a, b) + grid(b, a),
        estimator=estimator,
        replica_pmf_tolerance_kj_mol=0.75,
    )
    u = result["replica_uncertainty"]
    assert u["consistency"]["status"] == "within_tolerance"
    assert u["consistency"]["span_kj_mol"] == pytest.approx([0, 0], abs=1e-10)
    expected = 2 * RT * math.log(3)
    assert u["max_within_replica_block_span_kj_mol"] == pytest.approx([0, expected])
    for rep, direction in zip(u["replicas"], (-1, 1), strict=True):
        blocks = rep["time_blocks"]
        assert blocks["last_minus_first_kj_mol"] == pytest.approx([0, direction * expected])
        assert blocks["span_kj_mol"] == pytest.approx([0, expected])


def test_missing_block_cannot_look_like_stationary_pmf():
    a, missing = (30, 21), (35, 35)
    opts = dict(
        edges=[0, 1, 2],
        temperature_k=300,
        reference_bin=0,
        windows=grid(a, missing) + grid(a, a),
    )
    u = profile(**opts, blocks=2)["replica_uncertainty"]
    assert u["max_within_replica_block_span_kj_mol"] == [0, None]
    assert u["replicas"][0]["time_blocks"]["span_kj_mol"] == [0, None]
    assert u["replicas"][0]["time_blocks"]["last_minus_first_kj_mol"] == [0, None]
    assert u["replicas"][1]["time_blocks"]["span_kj_mol"] == [0, 0]
    assert "max_within_replica_block_span_kj_mol" not in profile(**opts)["replica_uncertainty"]


def test_matching_endpoints_do_not_hide_a_middle_excursion():
    rows = grid((30, 21), (14, 5))
    for row in rows:
        row["samples"].extend(row["samples"][:35])
    u = profile(
        edges=[0, 1, 2],
        temperature_k=300,
        reference_bin=0,
        windows=rows + rows,
        blocks=3,
    )["replica_uncertainty"]
    assert u["replicas"][0]["time_blocks"]["last_minus_first_kj_mol"] == [0, 0]
    assert u["max_within_replica_block_span_kj_mol"] == pytest.approx([0, 2 * RT * math.log(3)])
