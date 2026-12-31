"""Population counts complement means without assuming independent atoms."""

from itertools import product
from pathlib import Path

import numpy as np
import pytest
from chem_compute_md.bulk_rdf import bounded_frames
from packages.chem_compute_md.tests.test_bulk_rdf import CELLS, TOOL, XYZ, T, _fixture


def test_zero_and_two_neighbors_are_not_one():
    def sample(x, cutoff=0.5):
        return bounded_frames(
            times_ps=[0.0],
            xyz_nm=np.array([[[v, 0, 0] for v in x]]),
            boxes_nm=[np.eye(3) * 5],
            stride=1,
            _step_lags_ps=None,
            rdf_sites=dict(reference=[0, 1], neighbors=[2, 3], coordination_cutoff_nm=cutoff),
            rdf_edges_nm=[0, 0.5],
        )["rdf"]

    with pytest.raises(ValueError, match="positive RDF upper edge"):
        sample([0, 2, 0.5, 2.5], 0.4)
    one = sample([0, 2, 0.5, 2.5])
    mixed = sample([0, 2, 0.5, 4.5])
    assert one["coordination"] == mixed["coordination"] == [1.0]
    pure = one["coordination_population"]
    assert pure["inclusive"] and len(pure["states"]) == 1
    assert pure["states"][0]["neighbors"] == 1
    m = mixed["coordination_population"]["states"]
    assert [(r["neighbors"], r["probability"], r["first_reference"]) for r in m] == [
        (0, 0.5, 1),
        (2, 0.5, 0),
    ]
    assert all("site_ps" not in row for row in m)


def test_reference_straddles_pair_tiles():
    n = 182  # 182*181 > 32768, one center straddles two tiles.
    ids = list(range(n))
    result = bounded_frames(
        times_ps=[0.0],
        xyz_nm=np.zeros((1, n, 3)),
        boxes_nm=[np.eye(3) * 3],
        stride=1,
        _step_lags_ps=None,
        rdf_sites=dict(reference=ids, neighbors=ids[::-1], coordination_cutoff_nm=0.5),
        rdf_edges_nm=[0, 0.5, 1.0],
    )
    population = result["rdf"]["coordination_population"]
    assert population["states"] == [
        dict(neighbors=n - 1, site_frames=n, first_frame=0, first_reference=0, probability=1.0)
    ]


def test_resumed_coordination_and_indexed_examples(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    args = _fixture(tmp_path)
    args.update(chunk_frames=1, resume_encoding="gzip_base64")
    selection = dict(reference=[1, 2, 3], neighbors=[3, 1, 2], coordination_cutoff_nm=0.5)

    def call(**updates):
        response = chem_compute_call_tool(
            dict(
                server="md-analysis",
                tool=TOOL,
                arguments=args | dict(rdf_sites=selection) | updates,
            )
        )
        assert response["status"] == "ok", str(response)[:800]
        return response["result"]

    first = call(paths=args["paths"][:1])
    joined = call(resume_state=first["resume_state"])
    assert joined["recovery"]["reused_selected_frames"] == 3
    radial = joined["rdf"]
    pop = radial["coordination_population"]
    assert not pop["inclusive"]
    translations = np.array(list(product((-1, 0, 1), repeat=3)))
    counts = np.zeros((len(T), 3), int)
    for k, (points, cell) in enumerate(zip(XYZ, CELLS, strict=True)):
        for i in range(1, 4):
            for j in range(1, 4):
                if i == j:
                    continue
                r = min(np.linalg.norm(points[j] - points[i] + translations @ cell, axis=1))
                counts[k, i - 1] += int(r < 0.5)
    assert np.mean(counts) == pytest.approx(radial["coordination"][1])
    dt = np.diff(T)
    assert np.average(counts[:-1].mean(axis=1), weights=dt) == pytest.approx(
        radial["elapsed"]["coordination"][1]
    )
    states = pop["states"]
    assert [v["neighbors"] for v in states] == np.unique(counts).tolist()
    for state in states:
        matches = counts == state["neighbors"]
        k, i = np.argwhere(matches)[0]
        assert (state["first_frame"], state["first_reference"]) == (k, i + 1)
        assert state["site_frames"] == matches.sum()
        assert state["probability"] == pytest.approx(matches.mean())
        assert state["site_ps"] == pytest.approx(dt @ matches[:-1].sum(axis=1))
        assert state["elapsed_probability"] == pytest.approx(state["site_ps"] / (3 * T[-1]))
    frames = sorted({s["first_frame"] for s in states})
    replay = call(resume_state=joined["resume_state"], extract=frames)
    assert replay["new_frames"] == 0
    assert replay["rdf"]["coordination_population"] == pop
    assert [r["frame"] for r in replay["indexed_snapshots"]] == frames
    for record in replay["indexed_snapshots"]:
        np.testing.assert_allclose(record["xyz_nm"], XYZ[record["frame"]])
