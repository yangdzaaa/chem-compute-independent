"""Count independently enumerated minimum-image pairs in changing periodic cells."""

import asyncio
import csv
import json
from itertools import pairwise, product

import numpy as np
import pytest
from chem_compute_md.interface import analyze_segments
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_md.tests.test_aimd_mcp import _router

TOOL = "md_analysis_interface"
EDGES = np.arange(4) * 0.25
T = np.array([0, 0.25, 1, 1.5])
CELLS = np.array(
    [
        np.diag([2.0, 2.0, 2.0]),
        np.diag([3.0, 2.0, 2.0]),
        [[2.0, 0, 0], [0.5, 2.0, 0], [0, 0, 2.0]],
        np.diag([2.0, 3.0, 2.0]),
    ]
)
XYZ = np.array(
    [
        [[0, 0, 0], [1.875, 0, 0], [0.25, 0, 0], [0.75, 0, 0]],
        [[0, 0, 0], [2.5, 0, 0], [0.625, 0, 0], [1, 0, 0]],
        [[0, 0, 0], [0.5, 1.875, 0], [0.25, 0.25, 0], [0.75, 0.5, 0]],
        [[0, 0, 0], [0.375, 0, 0], [0.875, 0, 0], [0.25, 0, 0]],
    ]
)


def _fixture(root):
    md = pytest.importorskip("mdtraj")
    (root / "sites.gro").write_text(
        "sites\n4\n    1NA      NA    1   0.000   0.000   0.000\n"
        "    2HOH      O    2   1.875   0.000   0.000\n"
        "    3HOH      O    3   0.250   0.000   0.000\n"
        "    4HOH      O    4   0.750   0.000   0.000\n 2 2 2\n"
    )
    for name, slots, xyz in [
        ("first", slice(0, 3), XYZ),
        ("second", slice(2, None), XYZ),
        ("other", slice(None), XYZ[::-1]),
    ]:
        with md.open(str(root / (name + ".trr")), "w") as writer:
            writer.write(
                xyz[slots], time=T[slots], step=(4 * T[slots]).astype(np.int32), box=CELLS[slots]
            )
    args = skill_example("chem-md-real-compute-runbook", TOOL, case="bulk_rdf")
    args.update(
        topology=str(root / args["topology"]), paths=[str(root / name) for name in args["paths"]]
    )
    return args


def _reference(xyz, ref, neighbors, weights):
    translations = np.array(list(product((-1, 0, 1), repeat=3)))
    counts = np.zeros(3)
    pairs = [(a, b) for a in ref for b in neighbors if a != b]
    for points, cell, weight in zip(xyz, CELLS, weights, strict=True):
        for a, b in pairs:
            nearest = min(np.linalg.norm(points[b] - points[a] + translations @ cell, axis=1))
            for i, (lo, hi) in enumerate(pairwise(EDGES)):
                if lo <= nearest < hi or (nearest == hi == EDGES[-1]):
                    counts[i] += weight
    exposure = sum(w / np.linalg.det(cell) for w, cell in zip(weights, CELLS, strict=True))
    ideal = len(pairs) * exposure * 4 * np.pi / 3 * np.diff(EDGES**3)
    return counts, counts / ideal, np.cumsum(counts) / (sum(weights) * len(ref))


def test_bulk_rdf_groups_and_cutoff(tmp_path):
    args = _fixture(tmp_path)
    args["rdf_sites"] = dict(reference=[1, 2, 3], neighbors=[3, 1, 2])
    result = analyze_segments(**args, chunk_frames=1)
    assert "C" not in result and "N" not in result
    irregular = analyze_segments(
        **args, step_clock=dict(dt_ps=0.25, origin_ps=0, first_step=0, max_step_gap=3)
    )
    assert irregular["observed_time_range_ps"] == [0, 1.5]
    assert "rdf_sampling" not in irregular  # max_step_gap is not a uniform grid
    same = result["rdf"]
    assert same["same_group"] and same["ordered_pairs_per_frame"] == 6
    counts, g, coord = _reference(XYZ, [1, 2, 3], [1, 2, 3], np.ones(4))
    np.testing.assert_array_equal(same["pair_counts"], counts)
    np.testing.assert_allclose(same["g_r"], g)
    np.testing.assert_allclose(same["coordination"], coord)
    assert all(n % 2 == 0 for n in same["pair_counts"])
    for neighbors in [[0, 2], [0, 0], [6]]:
        with pytest.raises(ValueError, match="RDF"):
            analyze_segments(**(args | dict(rdf_sites=dict(reference=[1, 2], neighbors=neighbors))))
    with pytest.raises(ValueError, match="two atoms"):
        analyze_segments(**(args | dict(rdf_sites=dict(reference=[1], neighbors=[1]))))
    # 0.99 nm is valid in orthogonal boxes, but exceeds half the skew cell height.
    with pytest.raises(ValueError, match="half"):
        analyze_segments(**(args | dict(rdf_edges_nm=[0, 0.99])))
    with pytest.raises(ValueError, match="uniformly increasing"):
        analyze_segments(
            **{k: v for k, v in args.items() if k not in ("sampling_tick_ps", "max_interval_ps")}
        )


def test_bulk_rdf_reports_only_confirmed_cell_limit(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    args = _fixture(tmp_path)

    def call(edges):
        return chem_compute_call_tool(dict(
            server="md-analysis", tool=TOOL,
            arguments=args | dict(rdf_edges_nm=edges, chunk_frames=1),
        ))

    # Orthogonal frames allow 1 nm; the skew third frame does not.
    blocked = call([0, 0.99])
    assert blocked["status"] == "blocked"
    result = blocked["result"]
    assert result["blockers"] == ["md_rdf_radius_exceeds_cell"]
    assert result["requested_radius_nm"] == 0.99
    assert result["checked_batch_max_radius_nm"] == pytest.approx(2 / np.hypot(2, 0.5))
    assert not result["retry_permitted"] and "rdf" not in result
    assert "batch" in result["reason"] and str(tmp_path) not in str(result)
    assert call([0, 0.96])["status"] == "ok"
    for malformed in ([0, 1.2, 1.1], [-0.01, 1.2]):
        assert call(malformed)["status"] == "error"


def test_bulk_rdf_stdio(tmp_path):
    args = _fixture(tmp_path)
    args.update(resume_encoding="gzip_base64", chunk_frames=2)

    async def invoke():
        async with _router(tmp_path) as session:
            await session.call_tool("chem_compute_list_servers", {"compact": True})

            async def call(*, saved=False, error=False, **updates):
                reply = await session.call_tool(
                    "chem_compute_call_tool",
                    dict(
                        server="md-analysis",
                        tool=TOOL,
                        arguments=updates if saved else args | updates,
                    ),
                )
                payload = reply.structuredContent
                if error:
                    assert payload["status"] == "error", str(payload)[:800]
                    return
                assert payload["status"] == "ok", str(payload)[:800]
                return payload["result"]

            first = await call(paths=args["paths"][:1])
            joined = await call(resume_state=first["resume_state"])
            assert (
                joined["duplicates_removed"] == 1
                and joined["recovery"]["reused_selected_frames"] == 3
            )
            assert joined["frames"] == 4 and joined["detail"] == "rdf"
            result = joined["rdf"]
            assert result["ordered_pairs_per_frame"] == 3 and not result["same_group"]
            assert result["site_summary"]["neighbors"][0]["element"] == "O"
            assert result["site_summary"]["neighbors"][0]["count"] == 3
            counts, g, coord = _reference(XYZ, [0], [1, 2, 3], np.ones(4))
            np.testing.assert_array_equal(result["pair_counts"], counts)
            np.testing.assert_allclose(result["g_r"], g)
            np.testing.assert_allclose(result["coordination"], coord)
            held = result["elapsed"]
            weights = np.r_[np.diff(T), 0.0]
            observed, h, weighted_coord = _reference(XYZ, [0], [1, 2, 3], weights)
            np.testing.assert_allclose(held["pair_time_ps"], observed)
            np.testing.assert_allclose(held["g_r"], h)
            np.testing.assert_allclose(held["coordination"], weighted_coord)
            assert not np.allclose(h, g)
            replay = await call(resume_state=joined["resume_state"], resume_response="delta")
            assert replay["new_frames"] == 0 and replay["rdf"] == result
            combined = await call(
                seed=5,
                replicas=[dict(seed=9, paths=[str(tmp_path / "other.trr")])],
                project_root=str(tmp_path),
                execute=True,
                profile_report=dict(destination="fresh", label="Hydration"),
            )
            _, alt, alt_cn = _reference(XYZ[::-1], [0], [1, 2, 3], weights)
            np.testing.assert_allclose(combined["rdf"]["elapsed"]["g_r"]["mean"], (h + alt) / 2)
            np.testing.assert_allclose(
                combined["rdf"]["elapsed"]["g_r"]["replica_sem"], abs(h - alt) / 2, atol=1e-12
            )

            fresh = combined["profile_report"]["conditions"][0]
            np.testing.assert_allclose(fresh["g_r"]["mean"], combined["rdf"]["g_r"]["mean"])
            assert not (tmp_path / "fresh/density.csv").exists()
            for f in [*tmp_path.glob("*.trr"), tmp_path / "sites.gro"]:
                f.unlink()
            source = dict(
                saved=True,
                project_root=str(tmp_path),
                saved_profiles=[
                    dict(
                        label="Hydration",
                        path="fresh/profile-0.json",
                        sha256=fresh["profile_sha256"],
                    )
                ],
                profile_weighting="elapsed",
                profile_edges_nm=[0, 0.5, 0.75],
            )
            replay = await call(**source, execute=True, profile_report=dict(destination="merged"))
            merged = replay["profile_report"]["conditions"][0]
            mean = (h + alt) / 2
            # Two shells have volume ratio 1:7, not equal g(r) weight.
            expected = [(mean[0] + 7 * mean[1]) / 8, mean[2]]
            np.testing.assert_allclose(merged["g_r"]["mean"], expected)
            assert not np.isclose(expected[0], np.mean(mean[:2]))
            np.testing.assert_allclose(
                merged["coordination"]["mean"], ((weighted_coord + alt_cn) / 2)[1:]
            )
            np.testing.assert_allclose(
                merged["coordination"]["sem"], (abs(weighted_coord - alt_cn) / 2)[1:], atol=1e-12
            )
            dest = tmp_path / "merged"
            with (dest / "rdf.csv").open() as stream:
                table = list(csv.DictReader(stream))
            assert [float(r["g_r"]) for r in table] == pytest.approx(expected)
            for key, x in (("g_r", [0.25, 0.625]), ("coordination", [0.5, 0.75])):
                plot = json.loads((dest / f"{key}.plot.json").read_text())
                points = plot["datasets"][0]["points"]
                assert [pt["x"] for pt in points] == x
                assert [pt["y"] for pt in points] == pytest.approx(merged[key]["mean"])
                assert [pt["error"] for pt in points] == pytest.approx(merged[key]["sem"])
                assert (dest / f"{key}.png").read_bytes().startswith(b"\x89PNG")
            await call(**(source | dict(profile_edges_nm=[0, 0.37, 0.75])), error=True)

    asyncio.run(invoke())


def test_rdf_archive_cannot_invent_exposure_or_errors(tmp_path):
    from chem_compute_md.interface_report import compare_profiles

    source = analyze_segments(**_fixture(tmp_path))

    def review():
        return compare_profiles([source], [dict(label="Hydration")], None)["conditions"][0]

    assert review()["g_r"]["sem"] == [None] * 3
    source["rdf"]["sum_inverse_volume_nm3"] *= 2
    with pytest.raises(ValueError, match="inconsistent"):
        review()


def test_tiled_pairs_exclude_only_self():
    from chem_compute_md.interface import _vectors
    from chem_compute_md.online import pair_counts

    # Multiple pairs on exactly the same coordinates. The diagonal must be
    # excluded by atom ID across tile boundaries, not by a distance threshold.
    ids = list(range(200))
    xyz = np.zeros((1, 200, 3))
    xyz[:, 100:, 0] = 0.25
    counts = pair_counts(xyz, CELLS[:1], ids, ids, EDGES, _vectors, same_group=True)
    np.testing.assert_array_equal(counts, [2 * 100 * 99, 2 * 100 * 100, 0])


def test_reversing_sites_is_not_a_coordination_change(tmp_path):
    from chem_compute_md.interface_profile_statistics import capture_profile
    from chem_compute_md.interface_report import compare_profiles

    args = _fixture(tmp_path)

    def profile(ref, neighbors):
        sites = dict(reference=ref, neighbors=neighbors, coordination_cutoff_nm=0.5)
        return capture_profile(analyze_segments(**(args | dict(rdf_sites=sites))))

    labels = ["A", "B", "reordered", "same-group"]
    dest = tmp_path / "comparison"
    result = compare_profiles(
        [
            profile([0], [1, 2, 3]),
            profile([1, 2, 3], [0]),
            profile([0], [2, 3, 1]),
            profile([1, 2, 3], [1, 2, 3]),
        ],
        [dict(label=name) for name in labels],
        dest,
        profile_weighting="elapsed",
    )
    a, b, _, same = rows = result["conditions"]
    assert [r["matches_reference_selection"] for r in rows] == [True, False, True, False]
    assert [r["eligible_neighbors_per_reference"] for r in rows] == [3, 1, 3, 2]
    assert b["reference_atoms"] == 3 and "A" in b["shared_geometry"]
    assert a["g_r"] == b["g_r"]
    np.testing.assert_allclose(a["coordination"]["mean"], 3 * np.array(b["coordination"]["mean"]))
    assert same["coordination"]["sem_kind"] == "unavailable"
    inv_v = np.average(1 / np.linalg.det(CELLS[:-1]), weights=np.diff(T))
    for row in rows:
        assert row["runs"][0]["eligible_neighbor_density_nm3"] == pytest.approx(
            row["eligible_neighbors_per_reference"] * inv_v
        )
    for name in ("rdf.csv", "coordination-population.csv"):
        with (dest / name).open() as f:
            table = list(csv.DictReader(f))
        assert {r["condition"] for r in table if r["matches_reference_selection"] == "False"} == {
            "B", "same-group"
        }
        assert {
            (r["reference_atoms"], r["eligible_neighbors_per_reference"])
            for r in table if r["condition"] == "B"
        } == {("3", "1")}
    for name in ("coordination", "g_r", "coordination-population"):
        graph = json.loads((dest / f"{name}.plot.json").read_text())
        assert ["different sites" in d["label"] for d in graph["datasets"]] == [
            False, True, False, True
        ]


@pytest.mark.parametrize(
    ("values", "status", "span"),
    [
        ([1, 2, 3, 3], "no_interior_peak", None),
        ([0, 3, 1, 0, 0], "no_post_peak_rise", None),
        ([0, 2, 0, 0, 1], "empty_trough", [0.22, 0.34]),
        ([0, 2, 2, 1, 3, 0, 4], "binned_trough", [0.30, 0.34]),
    ],
)
def test_first_post_peak_minimum_preserves_bins_and_cutoff(values, status, span):
    from chem_compute_md.bulk_rdf import first_minimum

    edges = [0, 0.1, 0.22, 0.30, 0.34, 0.36, 0.4, 0.45]
    rdf = dict(edges_nm=edges[:len(values) + 1], g_r=values, pair_counts=values,
               coordination=np.cumsum(values).tolist())
    result = first_minimum(rdf, 0.1)
    assert result["requested_cutoff_nm"] == 0.1 and result["status"] == status
    assert result.get("range_nm") == span
    if status == "binned_trough":
        assert result["peak_range_nm"] == [0.1, 0.30]
        assert result["pair_count"] == 1 and result["coordination_at_edges"] == [4, 5]
