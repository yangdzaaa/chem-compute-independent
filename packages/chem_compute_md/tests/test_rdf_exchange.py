"""Distinguish identity changes even with identical pair histograms at every tick."""

import csv
from pathlib import Path

import numpy as np
import pytest
from chem_compute_md.interface import analyze_segments
from packages.chem_compute_md.tests.test_bulk_rdf import TOOL, _fixture


@pytest.fixture
def exchange(tmp_path):
    md = pytest.importorskip("mdtraj")
    _fixture(tmp_path)
    for name, ticks, identities in [
        ("fixed", range(6), [1] * 6),
        ("prefix", [0, 1, 2], [1, 1, 2]),
        ("tail", [2, 3, 4, 5], [2, 2, 3, 3]),
        ("gap", [4, 5], [3, 3]),
    ]:
        points = np.zeros((len(ticks), 4, 3))
        points[:, 1:, 0] = 0.25
        points[np.arange(len(ticks)), identities, 0] = 1.875
        with md.open(str(tmp_path / (name + ".trr")), "w") as f:
            f.write(
                points,
                time=np.array(ticks) * 0.25,
                step=np.array(ticks),
                box=np.tile([[2, 0, 0], [0.25, 2, 0], [0, 0, 2]], (len(ticks), 1, 1)),
            )
    return dict(
        paths=[str(tmp_path / "prefix.trr"), str(tmp_path / "tail.trr")],
        topology=str(tmp_path / "sites.gro"),
        detail="rdf",
        discard_ps=0,
        stride=1,
        seed=5,
        rdf_sites=dict(
            reference=[0], neighbors=[3, 1, 2], coordination_cutoff_nm=0.25, neighbor_exchange=True
        ),
        rdf_edges_nm=[0, 0.25, 0.5],
        sampling_tick_ps=0.25,
        max_interval_ps=0.25,
    )


def test_same_rdf_different_exchange(tmp_path, exchange):
    switched = analyze_segments(**exchange)["rdf"]
    stable = analyze_segments(**(exchange | dict(paths=[str(tmp_path / "fixed.trr")])))["rdf"]
    assert switched["pair_counts"] == stable["pair_counts"] == [6, 12]
    assert switched["coordination_population"] == stable["coordination_population"]
    assert switched["elapsed"]["coordination"] == stable["elapsed"]["coordination"] == [1, 3]
    control = stable["neighbor_exchange"]
    assert control["entries"] == control["exits"] == control["complete_spells"] == 0
    assert control["left_censored"] == control["right_censored"] == 1
    assert control["mean_complete_residence_ps"] is None
    observed = switched["neighbor_exchange"]
    assert observed["complete_spells"] == 1
    assert observed["entries"] == observed["exits"] == observed["turnover_intervals"] == 2
    assert observed["intervals"] == 5 and observed["site_time_ps"] == 1.25
    assert observed["mean_complete_residence_ps"] == 0.5
    assert observed["mean_complete_residence_bounds_ps"] == [0.25, 0.75]
    assert observed["left_censored"] == observed["right_censored"] == 1
    assert observed["first_turnover"] == dict(
        before_frame=1,
        after_frame=2,
        before_ps=0.25,
        after_ps=0.5,
        example_entering_atom=2,
        example_leaving_atom=1,
    )
    prefix = analyze_segments(**(exchange | dict(paths=exchange["paths"][:1], chunk_frames=1)))
    assert not prefix["rdf"]["neighbor_exchange"]["complete_spells"]
    replay = analyze_segments(**exchange, chunk_frames=1, resume_state=prefix["resume_state"])
    assert replay["rdf"]["neighbor_exchange"] == observed
    assert replay["duplicates_removed"] == 1 and replay["new_frames"] == 3
    with pytest.raises(ValueError, match="missing frame"):
        analyze_segments(
            **(
                exchange
                | dict(
                    paths=[exchange["paths"][0], str(tmp_path / "gap.trr")],
                    resume_state=prefix["resume_state"],
                )
            )
        )
    with pytest.raises(ValueError, match="one RDF reference"):
        analyze_segments(
            **(
                exchange
                | dict(rdf_sites=exchange["rdf_sites"] | dict(reference=[0, 1], neighbors=[2, 3]))
            )
        )
    with pytest.raises(ValueError, match="max_interval"):
        analyze_segments(**(exchange | dict(max_interval_ps=0.5)))


def test_pin_exchange_by_replica(tmp_path, exchange, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    def call(**args):
        reply = chem_compute_call_tool(
            dict(
                server="md-analysis", tool=TOOL, arguments=dict(project_root=str(tmp_path), **args)
            )
        )
        assert reply["status"] == "ok", str(reply)[:850]
        return reply["result"]

    extra = dict(seed=17, paths=[str(tmp_path / "fixed.trr")])
    result = call(
        **exchange,
        replicas=[extra],
        execute=True,
        profile_report=dict(label="shell", destination="pair"),
    )
    runs = result["replicas"]
    assert runs[0]["rdf"]["neighbor_exchange"]["turnover_intervals"] == 2
    assert runs[1]["rdf"]["neighbor_exchange"]["turnover_intervals"] == 0
    row = result["profile_report"]["conditions"][0]
    for file in [*tmp_path.glob("*.trr"), tmp_path / "sites.gro"]:
        file.unlink()
    again = call(
        saved_profiles=[
            dict(label="shell", path="pair/profile-0.json", sha256=row["profile_sha256"])
        ],
        execute=True,
        profile_report=dict(destination="replot"),
        profile_weighting="elapsed",
    )
    assert again["profile_report"]["conditions"][0]["runs"] == row["runs"]
    with (tmp_path / "replot/neighbor-exchange.csv").open() as source:
        a, b = csv.DictReader(source)
    assert a["after_frame"] == "2" and a["example_entering_atom"] == "2"
    assert a["mean_complete_residence_ps"] == "0.5"
    assert b["mean_complete_residence_ps"] == "" and b["turnover_intervals"] == "0"


def test_exchange_across_pair_tiles_and_closed_final_edge():
    from chem_compute_md.interface import _bins, _vectors
    from chem_compute_md.online import observe_rdf

    # The last neighbor starts a new pair tile, and the first is exactly on
    # the final inclusive RDF edge. Neither identity may be dropped.
    neighbors = list(range(1, 32770))
    xyz = np.zeros((2, 32770, 3))
    xyz[:, 1:, 0] = 0.5
    xyz[0, -1, 0] = xyz[1, 1, 0] = 0.25
    options = dict(
        rdf_edges_nm=[0, 0.25], rdf_sites=dict(coordination_cutoff_nm=0.25, neighbor_exchange=True)
    )
    stats = {}
    observe_rdf(
        stats,
        options,
        xyz,
        np.tile(np.eye(3) * 2, (2, 1, 1)),
        ([0], neighbors, False),
        _vectors,
        _bins,
        np.array([0.0, 1.0]),
    )
    assert stats["hist"] == [2]
    assert len(stats["neighbor_exchange"]["last"]["starts"]) == 1
    turnover = stats["neighbor_exchange"]["exchange"]["first_turnover"]
    assert turnover["example_leaving_atom"] == 32769 and turnover["example_entering_atom"] == 1


def test_empty_tiles_and_contact_carry():
    from chem_compute_md.stream_residence import observe_rdf_exchange, report_rdf_exchange

    # Two dry tiles, a two-frame visit, empty, then another final-frame visit.
    state = {}
    for i, flags in enumerate([[0, 0], [0, 0], [0, 1], [0, 1], [0, 0], [1, 0]]):
        observe_rdf_exchange(
            state, np.asarray([flags], bool), np.array([float(i)]), np.array([3, 8])
        )
    summary = report_rdf_exchange(state)
    assert summary["entries"] == 2 and summary["exits"] == 1
    assert summary["complete_spells"] == 1
    assert summary["mean_complete_residence_ps"] == 2
    assert summary["turnover_intervals"] == 0
    assert summary["right_censored"] == 1
