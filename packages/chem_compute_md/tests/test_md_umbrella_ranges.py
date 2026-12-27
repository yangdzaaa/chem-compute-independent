"""Check actual selected coordinates across restarts and continuous PMF support."""

import numpy as np
import pytest
from chem_compute_md.trajectory_sources import distance_windows
from packages.chem_compute_md.tests.test_md_sampling_evidence import _pair, _window

from chem_compute_md import bias


def test_selected_frames_cannot_be_reused_as_an_independent_replica(tmp_path):
    md = pytest.importorskip("mdtraj")
    top, split = _pair(tmp_path), _window(tmp_path)
    steps = np.arange(2, 7, dtype=np.int32)
    xyz = np.array([[[0, 0, 0], [2 - s / 10, 0, 0]] for s in steps])
    joined = split | dict(path=str(tmp_path / "joined.trr"), continuations=[])

    def write():
        with md.open(joined["path"], "w") as stream:
            stream.write(xyz, time=steps * 0.1 + 0.1, step=steps, box=np.tile(2 * np.eye(3), (5, 1, 1)))

    write()
    with pytest.raises(ValueError, match="reused umbrella trajectory"):
        distance_windows([split, joined], top, [0, 1], [0.3, 0.7])
    # The first frame differs, but lies outside the requested equilibrated interval.
    xyz[0, :, 1] = 0.5
    write()
    with pytest.raises(ValueError, match="reused umbrella trajectory"):
        distance_windows([split, joined], top, [0, 1], [0.4, 0.6])
    # Identical radial traces do not imply that the coordinates themselves match.
    rows, sources = distance_windows([split, joined], top, [0, 1], [0.3, 0.7])
    assert np.allclose(rows[0]["samples"], rows[1]["samples"])
    assert [s["duplicates_removed"] for s in sources] == [1, 0]


@pytest.mark.parametrize("estimator", ["wham", "mbar"])
def test_supported_ranges_never_bridge_holes_or_intermittent_bins(estimator):
    one = dict(center=0.5, k=1.0, samples=[0.5, 1.5, 4.5, 5.5, 0.5, 1.5, 3.5, 4.5])
    two = dict(center=1.5, k=1.0, samples=[0.5, 1.5, 4.5, 5.5] * 2)
    options = dict(
        edges=[0, 1, 2.25, 3, 4, 5, 6],
        temperature_k=300,
        estimator=estimator,
        windows=[one, two] * 2,
        replica_pmf_tolerance_kj_mol=0.1,
        reference_bin=1,
    )
    c = bias.profile(**options, blocks=2)["replica_uncertainty"]["consistency"]
    assert c["shared_supported_bins"] == [0, 1, 3, 4, 5]
    assert c["missing_block_support_bins"] == [3]
    assert c["supported_bin_ranges"] == [[0, 1], [4, 5]]
    assert c["reference_interval"] == dict(
        first_bin=0, last_bin=1, edges=[0, 2.25], max_span_kj_mol=0.0, blocks_per_replica=2
    )
    c = bias.profile(**options)["replica_uncertainty"]["consistency"]
    assert c["supported_bin_ranges"] == [[0, 1], [3, 5]]
    assert c["reference_interval"]["blocks_per_replica"] is None


def test_aligned_reference_alone_cannot_measure_a_contrast():
    rows = [dict(center=i, k=1, samples=[0.5, 1.5] * 4) for i in (0.5, 1.5)]
    result = bias.profile(
        temperature_k=300,
        edges=[0, 1, 2],
        windows=rows + [dict(row, samples=[0.5] * 7 + [1.5]) for row in rows],
        reference_bin=0,
        replica_pmf_tolerance_kj_mol=0.1,
    )
    c = result["replica_uncertainty"]["consistency"]
    assert c["outside_tolerance_bins"] == [1]
    assert c["supported_bin_ranges"] == [[0, 0]]
    assert c["reference_interval"] is None


def test_mbar_checks_pooled_budget_before_solving_each_grid(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("oversized pooled MBAR should fail before solving the replicas")

    monkeypatch.setattr(bias, "_solve_harmonic", unexpected)
    grid = [dict(center=i, k=1.0, samples=np.ones(8000)) for i in range(9)]
    with pytest.raises(ValueError, match="two million"):
        bias.profile(
            edges=[0, 4, 9], windows=grid * 3, estimator="mbar", temperature_k=300, reference_bin=0
        )
